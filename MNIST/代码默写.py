"""课堂练习：从一个 batch 看清训练步骤，无需下载或覆盖模型。"""

import torch
from torch import nn
from torch.utils.data import DataLoader

if __package__:
    from .digits.data import inputs, mnist
    from .digits.models import CNN, ROOT
else:
    from digits.data import inputs, mnist
    from digits.models import CNN, ROOT


def practice():
    torch.manual_seed(42)
    dataset = mnist(ROOT / "data", train=True)
    images, labels = next(iter(DataLoader(dataset, batch_size=64, shuffle=True)))
    x = inputs(images, "cnn")
    model = CNN()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    # 练习：遮住下面六行，自行写出一次参数更新。尝试移除 step，观察最后的差值。
    before = model.fc3.weight.detach().clone()
    optimizer.zero_grad()
    logits = model(x)
    loss = nn.functional.cross_entropy(logits, labels)
    loss.backward()
    optimizer.step()

    print(f"输入 {tuple(x.shape)} → 输出 {tuple(logits.shape)}，损失 {loss.item():.4f}")
    print("输出层最大权重变化：", (model.fc3.weight.detach() - before).abs().max().item())


if __name__ == "__main__":
    practice()
