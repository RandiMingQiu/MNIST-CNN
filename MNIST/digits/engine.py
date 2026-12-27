"""尽量让训练循环接近课本，记录指标时按样本数加权。"""

from dataclasses import dataclass

import torch
from torch import nn

from .data import inputs


# 教材第 5 章。调用方传入非空 DataLoader 和已移动到 device 的模型。返回整轮的样本平均交叉熵。
def train_epoch(model, loader, optimizer, name, device) -> float:
    # 验证阶段会调用 eval()。每轮训练前重新启用 Dropout，否则第二轮起就会失去随机失活效果。
    model.train()
    total = torch.zeros((), device=device)
    count = 0
    for images, labels in loader:
        # 先搬运紧凑的字节图像再按批转成浮点。标签保持整数类别编号，和模型输出放在同一设备上。
        x = inputs(images.to(device), name)
        y = labels.to(device)
        # 默认情况下 backward() 会累加梯度。这里每个批次独立更新，清空旧梯度但保留优化器的动量。
        optimizer.zero_grad(set_to_none=True)
        # 模型给出 [B, 10] 原始分数，y 为 [B]。交叉熵已包含对数概率运算，前面不要再套 softmax。
        loss = nn.functional.cross_entropy(model(x), y)
        # 反向传播只计算各参数的梯度并写入 .grad。真正修改参数的是下一行的 step()。
        loss.backward()
        optimizer.step()

        # detach 防止累计计算图；整轮结束才把标量从 GPU 取回。
        # 交叉熵默认返回批内均值。乘以本批实际张数还原损失总和，让不足一批的尾部样本获得相同权重。
        total += loss.detach() * len(y)
        count += len(y)
    return total.item() / count


# 评估结果同时服务于控制台、JSON 和图表。矩阵保存整数计数，便于按行求召回率、按列求精确率。
@dataclass
class Evaluation:
    loss: float
    matrix: torch.Tensor
    # 每个错例都保留原始灰度图、真实标签和预测类别，方便绘图时还原模型看到的内容。
    errors: list[tuple[torch.Tensor, int, int]]

    @property
    def accuracy(self) -> float:
        # 主对角线上的每张图都预测正确。分母从矩阵求和，使用 --limit 时也只统计实际评估过的图片。
        return self.matrix.diag().sum().item() / self.matrix.sum().item()

    def summary(self) -> dict:
        # 把张量转成普通 Python 数字和列表。错例图片另存于评估图中，避免让指标文件带上像素数组。
        return {
            "count": self.matrix.sum().item(),
            "correct": self.matrix.diag().sum().item(),
            "accuracy": self.accuracy,
            "loss": self.loss,
            "confusion_matrix": self.matrix.tolist(),
        }


# inference_mode 关闭梯度跟踪，eval() 切换 Dropout 的工作方式。两个开关相互独立。
@torch.inference_mode()
def evaluate(model, loader, name, device, max_errors=0) -> Evaluation:
    model.eval()
    total = torch.zeros((), device=device)
    # 标签和矩阵保留在 CPU，只有计算损失需要标签的设备副本。计数无需浮点精度。
    matrix = torch.zeros(10, 10, dtype=torch.long)
    errors = []
    for images, labels in loader:
        logits = model(inputs(images.to(device), name))
        # 评估时直接求各批损失之和，末尾统一除以样本总数。与训练时先求均值再乘批大小等价。
        total += nn.functional.cross_entropy(logits, labels.to(device), reduction="sum")
        # 沿类别维为每张图选出一个编号。softmax 不改变大小顺序，因此计算准确率时可省略。
        pred = logits.argmax(dim=1).cpu()
        # 10 * 真实类别 + 预测类别把每一对映射到唯一格子，行是真值、列是预测。
        # 例如真值 3 被认作 8 时计入编号 38。minlength 保证某些类别完全缺席时仍能重排为 10×10。
        matrix += torch.bincount(10 * labels + pred, minlength=100).reshape(10, 10)
        # 只限制用于展示的错例数量，所有图片仍参与上面的损失和矩阵统计。
        if len(errors) < max_errors:
            wrong = (pred != labels).nonzero().flatten()
            for i in wrong[: max_errors - len(errors)]:
                # 单张切片会共享整批图像的存储。克隆选中的小图，避免整个批次一直留在内存中。
                errors.append((images[i].clone(), int(labels[i]), int(pred[i])))
    return Evaluation(total.item() / matrix.sum().item(), matrix, errors)


@torch.inference_mode()
def predict(model, image, name, device):
    model.eval()
    # 单张图从 [28, 28] 变成批大小为 1 的输入，复用训练时的缩放规则。
    logits = model(inputs(image.unsqueeze(0).to(device), name))
    # 取第一个样本后只剩类别维。沿该维计算概率，返回 CPU 上的 10 个数，供排名或跨帧求平均。
    return logits[0].softmax(dim=0).cpu()
