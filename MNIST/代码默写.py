"""用 64 张图做一次 SGD 更新，比较更新前后的输出层权重。"""

import torch
from torch import nn
from torch.utils.data import DataLoader

# 直接执行这个文件时，Python 从当前脚本所在的目录找 digits。
if __package__:
    from .digits.data import inputs, mnist
    from .digits.models import CNN, ROOT
else:
    from digits.data import inputs, mnist
    from digits.models import CNN, ROOT


def practice():
    # 固定抽到的图片和初始权重，方便反复跑同一个例子。
    torch.manual_seed(42)
    dataset = mnist(ROOT / "data", train=True)
    # 只取第一批。images 的形状是 [64, 28, 28]，labels 里每张图对应一个整数。
    images, labels = next(iter(DataLoader(dataset, batch_size=64, shuffle=True)))
    x = inputs(images, "cnn")
    # 新建一个 CPU 模型，练习过程中不读写 .pth 文件。
    model = CNN()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    # 试着注释掉 optimizer.step() 再跑一次，看看最后一行会打印什么。
    # 只用 detach() 仍会共享存储，得再 clone() 一份才能留下更新前的值。
    before = model.fc3.weight.detach().clone()
    optimizer.zero_grad()
    logits = model(x)
    # 每行有 10 个分数，按标签算出 64 个损失后取平均。
    loss = nn.functional.cross_entropy(logits, labels)
    # 在 backward() 后打断点。此时 fc3.weight.grad 已经有值，fc3.weight 还没变。
    loss.backward()
    optimizer.step()

    # 看变化最大的那个权重。直接把差值相加，正负变化可能互相抵消。
    print(f"输入 {tuple(x.shape)} → 输出 {tuple(logits.shape)}，损失 {loss.item():.4f}")
    print("输出层最大权重变化：", (model.fc3.weight.detach() - before).abs().max().item())


if __name__ == "__main__":
    practice()
