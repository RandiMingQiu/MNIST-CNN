"""保留原有层名和参数形状，三个历史 state_dict 可以直接加载。"""

from pathlib import Path

import torch
from torch import nn

# 从源码文件定位 MNIST/，这样从仓库根目录和旧脚本所在目录启动时都能找到权重。
ROOT = Path(__file__).resolve().parents[1]
# 键名对应命令行的 --model。pro 是在自采图上微调过的 CNN，沿用相同的网络结构。
WEIGHTS = {
    "mlp": ROOT / "Mnist_model.pth",
    "cnn": ROOT / "CNN_MNIST_model.pth",
    "pro": ROOT / "CNN_MNIST_modelpro.pth",
}


# 教材第 3 章。下面用 B 表示本次实际送入的图片数，它可以随批次改变。
class MLP(nn.Module):
    def __init__(self):
        # 先初始化父类，赋给 self 的层才会被 PyTorch 注册，供优化器和 state_dict() 使用。
        super().__init__()
        # 每个隐藏单元读取整张图的 784 个灰度值。输出层的第 k 列对应数字 k。
        self.fc1 = nn.Linear(28 * 28, 100)
        self.fc2 = nn.Linear(100, 10)

    def forward(self, x):
        # [B, 1, 28, 28] → [B, 784] → [B, 100] → [B, 10]。
        # ReLU 把负值截为零。去掉这个非线性步骤，两层线性变换可以合并成一层。
        # 保留 batch 维，最后一批不足 batch_size 时也能正常工作。
        return self.fc2(torch.relu(self.fc1(x.flatten(1))))


# 教材第 6、7 章。两个卷积层沿空间维共享权重，同一组核可在不同位置寻找笔画。
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        # 参数依次是输入通道数、输出通道数、核边长。第二层的每个核会同时读取前一层的 10 个通道。
        self.conv1 = nn.Conv2d(1, 10, 3)
        self.conv2 = nn.Conv2d(10, 20, 3)
        # 默认步长等于窗口边长。池化层没有可学习参数，两次降采样可以共用同一实例。
        self.pool = nn.MaxPool2d(2)
        # 20 × 5 × 5 来自第二次池化的输出。改输入分辨率、卷积核或步长时要重新核对这个数。
        self.fc1 = nn.Linear(20 * 5 * 5, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 10)
        # 训练时随机将 40% 的激活置零（按概率抽取），并将保留值除以 0.6。eval() 会停用这一步。
        self.dropout = nn.Dropout(0.4)

    def forward(self, x):
        # 无填充、步长为 1 的 3×3 卷积让每边缩短 2。池化后向下取整，边长依次为 28→26→13→11→5。
        x = self.pool(torch.relu(self.conv1(x)))  # [B, 10, 13, 13]
        x = self.pool(torch.relu(self.conv2(x)))  # [B, 20, 5, 5]
        # 只展平特征维。两次调用同一个 Dropout 层时，每次前向计算都会重新抽取掩码（训练模式）。
        x = self.dropout(torch.relu(self.fc1(x.flatten(1))))
        x = self.dropout(torch.relu(self.fc2(x)))
        # 交叉熵内部处理 log_softmax，输出层直接返回 10 个 logits。
        return self.fc3(x)


def build_model(name: str, weights: Path | None = None) -> nn.Module:
    # weights=None 表示使用随机初始化。选择内置文件的策略在 cli.main 中，构建函数不自行读取默认权重。
    if name not in WEIGHTS:
        raise ValueError(f"未知模型：{name}")
    model = MLP() if name == "mlp" else CNN()
    if weights is not None:
        if not weights.is_file():
            raise FileNotFoundError(f"找不到权重文件：{weights}")
        # 先在 CPU 上恢复参数，使 GPU 训练的权重也能在无 GPU 的机器上读取。
        # 这里只需要可信文件里的参数字典。模型随后由调用方整体移动到目标设备。
        state = torch.load(weights, map_location="cpu", weights_only=True)
        try:
            # 保留默认的严格匹配，防止某一层漏加载却继续使用随机参数。原始错误通过异常链保留下来。
            model.load_state_dict(state)
        except (RuntimeError, TypeError) as exc:
            raise ValueError(
                f"{weights} 与 {name} 结构不匹配，请检查 --model 和 --weights"
            ) from exc
    return model
