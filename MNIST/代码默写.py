"""课堂练习：从一个 batch 看清训练步骤，无需下载或覆盖模型。"""

import torch
from torch import nn
from torch.utils.data import DataLoader

# 从模块运行时用相对导入，直接执行文件时从脚本所在目录查找 digits。
if __package__:
    from .digits.data import inputs, mnist
    from .digits.models import CNN, ROOT
else:
    from digits.data import inputs, mnist
    from digits.models import CNN, ROOT


def practice():
    # 固定随机初始化和抽样的起点，方便只改变一个训练步骤后对照输出。
    torch.manual_seed(42)
    dataset = mnist(ROOT / "data", train=True)
    # 从打乱后的训练集只取一个批次。images 是灰度字节图，labels 是 64 个数字标签。
    images, labels = next(iter(DataLoader(dataset, batch_size=64, shuffle=True)))
    x = inputs(images, "cnn")
    # 这里使用随机初始参数，不读取或写回历史权重。模型和样本都在 CPU 上。
    model = CNN()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    # 练习：遮住下面六行，自行写出一次参数更新。尝试移除 step，观察最后的差值。
    # detach 停止追踪梯度，clone 复制数值。少了复制，更新前后的张量就会共享同一块存储。
    before = model.fc3.weight.detach().clone()
    optimizer.zero_grad()
    logits = model(x)
    # 每张图的 10 个原始分数与一个正确类别配对。交叉熵把 64 个样本的损失平均成一个标量。
    loss = nn.functional.cross_entropy(logits, labels)
    # 在下一行之后查看 fc3.weight.grad 可看到梯度。再执行 step()，权重本身才会发生变化。
    loss.backward()
    optimizer.step()

    # 求最大绝对变化，避免正负更新相互抵消。这个值能证明发生了更新，不能代表准确率提高了。
    print(f"输入 {tuple(x.shape)} → 输出 {tuple(logits.shape)}，损失 {loss.item():.4f}")
    print("输出层最大权重变化：", (model.fc3.weight.detach() - before).abs().max().item())


if __name__ == "__main__":
    practice()
