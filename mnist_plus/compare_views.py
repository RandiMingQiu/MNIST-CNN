import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import BLACK, RAW, ROOT, inputs, training_split
from .inference import load_selected, views


def transforms(x):
    # 五视图的平移补上四个对角方向
    p = F.pad(x, (1, 1, 1, 1), value=BLACK)
    shifted = list(views(x, 5))
    diagonal = [p[:, :, r : r + 28, c : c + 28] for r in (0, 2) for c in (0, 2)]
    # 同一个像素移动半格时，取原图和相邻像素的线性插值。
    half = [(x + t) * 0.5 for t in shifted[1:]]
    turned = list(views(x, 9))[5:]
    # 旋转、缩放和四个平移方向交叉组合。所有几何参数与类别无关。
    cross = [v for t in turned for v in list(views(t, 5))[1:]]
    return shifted + diagonal + half + turned + cross


groups = {
    "base": list(range(5)),
    "grid": list(range(9)),
    "half": [0, 9, 10, 11, 12],
    "grid_rotate_scale": list(range(9)) + list(range(13, 17)),
    "cross_rotate_scale": list(range(5)) + list(range(13, 33)),
    "half_rotate_scale": [0, 9, 10, 11, 12, 13, 14, 15, 16],
}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description="在验证集比较不同平移、旋转和缩放方法")
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    _, val = training_split(args.raw)
    ensemble = load_selected(ROOT / "weights", ROOT / "results/selection.json")
    target = []
    parts = []
    for images, y in DataLoader(val, batch_size=32):
        target.append(y)
        batch = torch.cat(transforms(inputs(images)))
        z = torch.stack(
            [net(batch).view(33, len(y), 10) for net in ensemble.members.values()]
        ).mean(0)
        parts.append(z)
    results = {}
    y = torch.cat(target)
    scores = torch.cat(parts, 1)
    for k, idx in groups.items():
        final = scores[idx].mean(0)
        results[k] = dict(
            views=len(idx),
            errors=int((final.argmax(1) != y).sum()),
            loss=F.cross_entropy(final, y).item(),
        )
    print(results, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
