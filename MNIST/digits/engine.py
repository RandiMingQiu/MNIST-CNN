"""按批训练和评估，损失按样本取平均。"""

from dataclasses import dataclass

import torch
from torch import nn

from .data import inputs


# loader 至少要有一个批次。调用前先把模型放到 device 上。
def train_epoch(model, loader, optimizer, name, device) -> float:
    # 上一轮验证关掉了 Dropout，每轮开头都要切回训练模式。
    model.train()
    total = torch.zeros((), device=device)
    count = 0
    for images, labels in loader:
        # uint8 图像传到设备上再转 float32，传输的数据量只有先转换时的四分之一。
        x = inputs(images.to(device), name)
        y = labels.to(device)
        # backward() 会累加梯度。清掉上一批的梯度，SGD 的动量仍然保留。
        optimizer.zero_grad(set_to_none=True)
        # 每张图有 10 个 logits，只配一个整数标签。cross_entropy 内部会算 log_softmax。
        loss = nn.functional.cross_entropy(model(x), y)
        # backward() 写入 .grad，step() 再按梯度改权重。
        loss.backward()
        optimizer.step()

        # detach() 让累计值脱离计算图。整轮只调一次 item()，免去每批等待 GPU 返回结果。
        # 最后一批可能不足 64 张。把每批的平均损失乘回实际张数，再求全体样本的平均。
        total += loss.detach() * len(y)
        count += len(y)
    return total.item() / count


# 混淆矩阵按行统计真实类别，按列统计预测类别。
@dataclass
class Evaluation:
    loss: float
    matrix: torch.Tensor
    # 保留原始灰度图、标签和预测值，画错例时不用再读一遍数据集。
    errors: list[tuple[torch.Tensor, int, int]]

    @property
    def accuracy(self) -> float:
        # 分母从矩阵里算，加了 --limit 时就只算实际评估过的图。
        return self.matrix.diag().sum().item() / self.matrix.sum().item()

    def summary(self) -> dict:
        # metrics.json 只存计数和指标，错例另画在 evaluation.png 里。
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
    # 矩阵在 CPU 上计数，算损失时另传一份标签到模型所在的设备。
    matrix = torch.zeros(10, 10, dtype=torch.long)
    errors = []
    for images, labels in loader:
        logits = model(inputs(images.to(device), name))
        # 这里直接按批求和，最后再除以图片总数。
        total += nn.functional.cross_entropy(logits, labels.to(device), reduction="sum")
        # softmax 不改变排名，取最大值的下标就能得到预测类别。
        pred = logits.argmax(dim=1).cpu()
        # 例如把 3 认成 8，就给编号 38 加一。排成 10 列后，正好落在 matrix[3, 8]。
        # 即使一个 9 都没出现，minlength 也会补足 100 个格子。
        matrix += torch.bincount(10 * labels + pred, minlength=100).reshape(10, 10)
        # 只截取前几个错例用于绘图，统计仍覆盖整批图片。
        if len(errors) < max_errors:
            wrong = (pred != labels).nonzero().flatten()
            for i in wrong[: max_errors - len(errors)]:
                # 切片和整批图片共用存储。单独复制错图，才能释放这一批的其他图片。
                errors.append((images[i].clone(), int(labels[i]), int(pred[i])))
    return Evaluation(total.item() / matrix.sum().item(), matrix, errors)


@torch.inference_mode()
def predict(model, image, name, device):
    model.eval()
    # 补上批次维，让单张图和训练图片走同一套预处理。
    logits = model(inputs(image.unsqueeze(0).to(device), name))
    # 取出唯一的样本后，维度 0 就是类别。返回 CPU 上的十个概率，供显示和多帧平均。
    return logits[0].softmax(dim=0).cpu()
