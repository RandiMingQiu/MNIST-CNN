"""推理和验证共用同一套固定变换。训练用的随机变换不会出现在这里。"""

import hashlib
import json
import math
from itertools import combinations

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import BLACK, SPLIT_SEED, inputs, training_split
from .network import RECIPES, DeepCNN

# 组数对应 views() 依次生成的原图、四张平移图、两张旋转图和两张缩放图。
VIEW_COUNTS = (1, 5, 9)


def views(x, count):
    """原图总是排在第一位。平移时补黑边，不让笔画从另一侧绕回来。"""
    if count not in VIEW_COUNTS:
        raise ValueError(f"无效的视图数 {count}")
    yield x
    if count == 1:
        return
    h, w = x.shape[-2:]
    padded = F.pad(x, (1, 1, 1, 1), value=BLACK)
    for row, col in ((0, 1), (2, 1), (1, 0), (1, 2)):
        yield padded[:, :, row : row + h, col : col + w]
    if count == 5:
        return
    angle = math.radians(5)
    c, s = math.cos(angle), math.sin(angle)
    for a, b in ((c, s), (c, -s), (0.94, 0), (1.06, 0)):
        matrix = x.new_tensor([[a, -b, 0], [b, a, 0]]).expand(len(x), -1, -1)
        grid = F.affine_grid(matrix, x.shape, align_corners=False)
        yield F.grid_sample(x - BLACK, grid, align_corners=False) + BLACK


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_network(name, weights):
    model = DeepCNN() if name == "deep" else RECIPES[name][0]()
    state = torch.load(weights / f"{name}.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.to(memory_format=torch.channels_last).eval()


class Ensemble(nn.Module):
    def __init__(self, members, count):
        super().__init__()
        self.members = nn.ModuleDict(members)
        self.count = count

    def view_scores(self, x):
        # 各张图片在每一组中的顺序相同，还原为 [视图数, 批大小, 类别数]。
        batch = torch.cat(list(views(x, self.count)))
        return {k: net(batch).view(self.count, len(x), 10) for k, net in self.members.items()}

    def forward(self, x):
        scores = self.view_scores(x)
        # 先分别平均每个模型的原始分数，再平均各模型。softmax 只在显示概率时调用。
        return torch.stack([v.mean(0) for v in scores.values()]).mean(0)


def load_selected(weights, selection):
    report = json.loads(selection.read_text(encoding="utf-8"))
    best = report["selected"]
    if not best["members"] or best["views"] not in VIEW_COUNTS:
        raise ValueError("验证记录的模型列表或视图数量有误")
    members = {}
    for name in best["members"]:
        if (
            name not in (*RECIPES, "deep")
            or fingerprint(weights / f"{name}.pth") != report["sha256"][name]
        ):
            raise ValueError(f"{name} 与验证记录中的权重不同，请重新执行 select")
        members[name] = load_network(name, weights)
    return Ensemble(members, best["views"]).eval()


def rank_candidates(scores, labels):
    """只按验证集排名。答对数相同时选平均交叉熵较小的方案。"""
    rows = []
    for count in VIEW_COUNTS:
        averaged = {k: v[:count].mean(0) for k, v in scores.items()}
        for size in range(1, len(averaged) + 1):
            for names in combinations(averaged, size):
                logits = torch.stack([averaged[n] for n in names]).mean(0)
                correct = int((logits.argmax(1) == labels).sum())
                loss = F.cross_entropy(logits, labels).item()
                rows.append(dict(members=list(names), views=count, correct=correct, loss=loss))
    return sorted(rows, key=lambda row: (-row["correct"], row["loss"]))


@torch.inference_mode()
def select(raw, weights, *, first_round=False):
    # 只读官方训练集，且每个网络只需算一次 9 视图预测。其他组合复用这些分数。
    _, validation = training_split(raw)
    names = list(RECIPES)
    if not first_round:
        names.append("deep")
    members = {k: load_network(k, weights) for k in names}
    model = Ensemble(members, max(VIEW_COUNTS)).eval()
    labels = []
    batches = {k: [] for k in members}
    for images, target in DataLoader(validation, batch_size=64):
        labels.append(target)
        for k, scores in model.view_scores(inputs(images)).items():
            batches[k].append(scores)
    scores = {k: torch.cat(chunks, dim=1) for k, chunks in batches.items()}
    ranked = rank_candidates(scores, torch.cat(labels))
    return dict(
        split_seed=SPLIT_SEED,
        count=len(validation),
        sha256={k: fingerprint(weights / f"{k}.pth") for k in members},
        selected=ranked[0],
        candidates=ranked,
    )
