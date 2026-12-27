"""在相同的 54,000 张训练图上训练更深的网络，验证参数的指数移动平均。"""

import argparse
import json
import math
from copy import deepcopy
from pathlib import Path

import torch
from torch.nn import functional as F

from .data import BLACK, RAW, inputs, training_split
from .network import DeepCNN


def transform(x):
    # 除随机旋转、平移外，约八分之一的样本保留原始像素。
    a, u, v, scale, shift, keep = torch.rand(6, len(x), device=x.device).mul_(2).sub_(1)
    a *= math.radians(15)
    zoom = 1 + scale * 0.09
    c, s = a.cos() * zoom, a.sin() * zoom
    theta = torch.stack([c, -s + 0.07 * shift, u * 0.18, s, c, v * 0.18], 1).view(-1, 2, 3)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    warped = F.grid_sample(x - BLACK, grid, align_corners=False) + BLACK
    return torch.where((keep < -0.75).view(-1, 1, 1, 1), x, warped)


@torch.no_grad()
def update_ema(average, net, decay):
    # 同步平滑批归一化的均值和方差。计数器是整数，直接复制。
    for a, b in zip(average.state_dict().values(), net.state_dict().values(), strict=True):
        if a.is_floating_point():
            a.lerp_(b, 1 - decay)
        else:
            a.copy_(b)


@torch.inference_mode()
def score(model, x, y):
    logits = torch.cat([model(batch) for batch in x.split(256)])
    return F.cross_entropy(logits, y).item(), (logits.argmax(1) == y).sum().item()


def fit(out, raw=RAW, device="cpu"):
    torch.set_num_threads(2)
    torch.manual_seed(1801)
    train, val = training_split(raw)
    # 只在内存中保留官方 train 文件，按索引切分。验证图永远不进训练循环。
    images, labels = train.dataset.tensors
    x, y = inputs(images[train.indices].to(device)), labels[train.indices].to(device)
    vx, vy = inputs(images[val.indices].to(device)), labels[val.indices].to(device)
    model = DeepCNN().to(device=device, memory_format=torch.channels_last)
    average = deepcopy(model).eval().requires_grad_(False)
    epochs, batch = 36, 256
    opt = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=0.003,
        epochs=epochs,
        steps_per_epoch=math.ceil(len(x) / batch),
        pct_start=0.08,
        cycle_momentum=False,
        div_factor=6,
        final_div_factor=20,
    )
    out.mkdir(parents=True, exist_ok=False)
    history = []
    best = math.inf
    step = 0
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = torch.zeros((), device=device)
        for ids in torch.randperm(len(x), device=device).split(batch):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(transform(x[ids])), y[ids])
            loss.backward()
            opt.step()
            schedule.step()
            step += 1
            # 前期减小衰减，免得随机初始参数长期影响平均值。
            update_ema(average, model, min(0.995, step / (step + 10)))
            loss_sum += loss.detach() * len(ids)
        val_loss, correct = score(average, vx, vy)
        train_loss = loss_sum.item() / len(x)
        if not math.isfinite(val_loss + train_loss):
            raise ValueError("非有限损失")
        if val_loss < best:
            best = val_loss
            torch.save(average.state_dict(), out / "best.pth")
        history.append(
            dict(
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                val_accuracy=correct / len(vy),
            )
        )
        (out / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        print(
            f"{epoch}/{epochs} train={train_loss:.5f} val={val_loss:.5f} correct={correct}/{len(vy)}",
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--raw", type=Path, default=RAW)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    args = p.parse_args()
    fit(args.out, args.raw, args.device)
