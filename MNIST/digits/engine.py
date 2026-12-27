"""尽量让训练循环接近课本，记录指标时按样本数加权。"""

from dataclasses import dataclass

import torch
from torch import nn

from .data import inputs


def train_epoch(model, loader, optimizer, name, device) -> float:
    model.train()
    total = torch.zeros((), device=device)
    count = 0
    for images, labels in loader:
        x = inputs(images.to(device), name)
        y = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(x), y)
        loss.backward()
        optimizer.step()

        # detach 防止累计计算图；整轮结束才把标量从 GPU 取回。
        total += loss.detach() * len(y)
        count += len(y)
    return total.item() / count


@dataclass
class Evaluation:
    loss: float
    matrix: torch.Tensor
    errors: list[tuple[torch.Tensor, int, int]]

    @property
    def accuracy(self) -> float:
        return self.matrix.diag().sum().item() / self.matrix.sum().item()

    def summary(self) -> dict:
        return {
            "count": self.matrix.sum().item(),
            "correct": self.matrix.diag().sum().item(),
            "accuracy": self.accuracy,
            "loss": self.loss,
            "confusion_matrix": self.matrix.tolist(),
        }


@torch.inference_mode()
def evaluate(model, loader, name, device, max_errors=0) -> Evaluation:
    model.eval()
    total = torch.zeros((), device=device)
    matrix = torch.zeros(10, 10, dtype=torch.long)
    errors = []
    for images, labels in loader:
        logits = model(inputs(images.to(device), name))
        total += nn.functional.cross_entropy(logits, labels.to(device), reduction="sum")
        pred = logits.argmax(dim=1).cpu()
        # 10 * 真实类别 + 预测类别把每一对映射到唯一格子，行是真值、列是预测。
        matrix += torch.bincount(10 * labels + pred, minlength=100).reshape(10, 10)
        if len(errors) < max_errors:
            wrong = (pred != labels).nonzero().flatten()
            for i in wrong[: max_errors - len(errors)]:
                errors.append((images[i].clone(), int(labels[i]), int(pred[i])))
    return Evaluation(total.item() / matrix.sum().item(), matrix, errors)


@torch.inference_mode()
def predict(model, image, name, device):
    model.eval()
    logits = model(inputs(image.unsqueeze(0).to(device), name))
    return logits[0].softmax(dim=0).cpu()
