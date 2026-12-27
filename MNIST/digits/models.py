"""MLP 和 CNN 的层名、尺寸与仓库里的三份权重对应。"""

from pathlib import Path

import torch
from torch import nn

# 相对源码定位权重，启动目录可以是项目根目录，也可以是 MNIST/。
ROOT = Path(__file__).resolve().parents[1]
# pro 沿用 CNN 的层结构，换成自采数据微调后的参数。
WEIGHTS = {
    "mlp": ROOT / "Mnist_model.pth",
    "cnn": ROOT / "CNN_MNIST_model.pth",
    "pro": ROOT / "CNN_MNIST_modelpro.pth",
}


# 下文的 B 是这一批的实际张数，最后一批往往少一些。
class MLP(nn.Module):
    def __init__(self):
        # 先初始化 nn.Module，后面赋给 self 的层才会注册到模型里。
        super().__init__()
        # 每个隐藏单元都读入整张图的 784 个像素。输出的第 k 列对应数字 k。
        self.fc1 = nn.Linear(28 * 28, 100)
        self.fc2 = nn.Linear(100, 10)

    def forward(self, x):
        # [B, 1, 28, 28] → [B, 784] → [B, 100] → [B, 10]。
        # 去掉 ReLU 后，两次线性变换可以合并成一次。
        # 从维度 1 开始展平，保留 B。
        return self.fc2(torch.relu(self.fc1(x.flatten(1))))


# 每个卷积核在图上滑动，各位置共用同一组权重。
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        # 三个参数依次表示输入通道、输出通道、核边长。第二层每个核都有 10 × 3 × 3 个权重。
        self.conv1 = nn.Conv2d(1, 10, 3)
        self.conv2 = nn.Conv2d(10, 20, 3)
        # 步长默认等于窗口边长。最大池化没有可训练参数，两处共用一个实例。
        self.pool = nn.MaxPool2d(2)
        # 第二次池化后是 20 张 5×5 特征图。改输入尺寸或步长时要重算这里的 500。
        self.fc1 = nn.Linear(20 * 5 * 5, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 10)
        # 训练时每个值有 0.4 的概率被置零，其余值除以 0.6。eval() 时原样通过。
        self.dropout = nn.Dropout(0.4)

    def forward(self, x):
        # 3×3 卷积不补边，边长减 2。池化时 11 除以 2 向下取整，最后剩 5。
        x = self.pool(torch.relu(self.conv1(x)))  # [B, 10, 13, 13]
        x = self.pool(torch.relu(self.conv2(x)))  # [B, 20, 5, 5]
        # 两次调用同一个 Dropout，训练时各抽一次掩码。
        x = self.dropout(torch.relu(self.fc1(x.flatten(1))))
        x = self.dropout(torch.relu(self.fc2(x)))
        # 交叉熵内部处理 log_softmax，输出层直接返回 10 个 logits。
        return self.fc3(x)


def build_model(name: str, weights: Path | None = None) -> nn.Module:
    # 省略 weights 就随机初始化。命令行要加载哪份默认文件由 cli.main 决定。
    if name not in WEIGHTS:
        raise ValueError(f"未知模型：{name}")
    model = MLP() if name == "mlp" else CNN()
    if weights is not None:
        if not weights.is_file():
            raise FileNotFoundError(f"找不到权重文件：{weights}")
        # 先映射到 CPU，这样没有显卡也能读 GPU 上保存的权重。
        # 只从可信来源加载参数字典，设备由调用方用 model.to(...) 指定。
        state = torch.load(weights, map_location="cpu", weights_only=True)
        try:
            # 沿用严格匹配。改了层名或尺寸就报错，免得漏掉一层还在用随机参数。
            model.load_state_dict(state)
        except (RuntimeError, TypeError) as exc:
            raise ValueError(
                f"{weights} 与 {name} 结构不匹配，请检查 --model 和 --weights"
            ) from exc
    return model
