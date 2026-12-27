"""每个方案单独训练。用验证集平均交叉熵选择权重。"""

import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import RAW, SPLIT_SEED, inputs, training_split
from .network import RECIPES, augment


@torch.inference_mode()
def validate(model, loader, device):
    model.eval()
    total = torch.zeros((), device=device)
    correct = 0
    for images, labels in loader:
        logits = model(inputs(images.to(device)))
        total += nn.functional.cross_entropy(logits, labels.to(device), reduction="sum")
        correct += (logits.argmax(1).cpu() == labels).sum().item()
    return total.item() / len(loader.dataset), correct / len(loader.dataset)


def fit(name, out, raw=RAW, device="cpu"):
    factory, seed, epochs, threads = RECIPES[name]
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    model = factory().to(device=device, memory_format=torch.channels_last)
    train, val = training_split(raw)
    loader = DataLoader(train, batch_size=256, shuffle=True)
    check = DataLoader(val, batch_size=256)
    out.mkdir(parents=True, exist_ok=False)
    config = dict(
        recipe=name,
        seed=seed,
        split_seed=SPLIT_SEED,
        epochs=epochs,
        threads=threads,
        device=device,
        torch=torch.__version__,
        batch_size=256,
        optimizer="AdamW",
        lr=0.003,
        weight_decay=0.01,
        final_lr=0.003 * 0.02,
    )
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    # 三种训练都用相同的优化器。每批调一次学习率，最后降到初始值的 2%。
    opt = torch.optim.AdamW(
        model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs * len(loader), eta_min=config["final_lr"]
    )
    history = []
    best = math.inf
    for epoch in range(1, epochs + 1):
        # 上一轮验证关闭了 Dropout 和批归一化的统计更新。
        model.train()
        total = torch.zeros((), device=device)
        for images, labels in loader:
            x = augment(inputs(images.to(device)), elastic=name == "elastic")
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x), labels.to(device))
            loss.backward()
            opt.step()
            schedule.step()
            # 最后一批只有 240 张，也要按实际样本数计算损失。
            total += loss.detach() * len(labels)
        val_loss, accuracy = validate(model, check, device)
        train_loss = total.item() / len(train)
        if not math.isfinite(train_loss + val_loss):
            raise ValueError("损失异常，终止训练")
        # 按原始交叉熵比较，终端打印的五位小数只供阅读。
        if val_loss < best:
            torch.save(model.state_dict(), out / "best.pth")
            best = val_loss
        history.append(
            dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss, val_accuracy=accuracy)
        )
        (out / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        print(
            f"{epoch}/{epochs} train={train_loss:.5f} val={val_loss:.5f} acc={accuracy:.2%}",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", choices=RECIPES)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    args = parser.parse_args()
    fit(args.recipe, args.out, args.raw, args.device)
