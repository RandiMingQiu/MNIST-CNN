"""保留原有层名和参数形状，三个历史 state_dict 可以直接加载。"""

from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = {
    "mlp": ROOT / "Mnist_model.pth",
    "cnn": ROOT / "CNN_MNIST_model.pth",
    "pro": ROOT / "CNN_MNIST_modelpro.pth",
}


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(28 * 28, 100)
        self.fc2 = nn.Linear(100, 10)

    def forward(self, x):
        # 保留 batch 维，最后一批不足 batch_size 时也能正常工作。
        return self.fc2(torch.relu(self.fc1(x.flatten(1))))


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 10, 3)
        self.conv2 = nn.Conv2d(10, 20, 3)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(20 * 5 * 5, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 10)
        self.dropout = nn.Dropout(0.4)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))  # [B, 10, 13, 13]
        x = self.pool(torch.relu(self.conv2(x)))  # [B, 20, 5, 5]
        x = self.dropout(torch.relu(self.fc1(x.flatten(1))))
        x = self.dropout(torch.relu(self.fc2(x)))
        # 交叉熵内部处理 log_softmax，输出层直接返回 10 个 logits。
        return self.fc3(x)


def build_model(name: str, weights: Path | None = None) -> nn.Module:
    if name not in WEIGHTS:
        raise ValueError(f"未知模型：{name}")
    model = MLP() if name == "mlp" else CNN()
    if weights is not None:
        if not weights.is_file():
            raise FileNotFoundError(f"找不到权重文件：{weights}")
        state = torch.load(weights, map_location="cpu", weights_only=True)
        try:
            model.load_state_dict(state)
        except (RuntimeError, TypeError) as exc:
            raise ValueError(
                f"{weights} 与 {name} 结构不匹配，请检查 --model 和 --weights"
            ) from exc
    return model
