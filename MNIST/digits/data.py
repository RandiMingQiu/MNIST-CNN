"""数据在 CPU 上保留 uint8，到训练或推理时统一按批转换。"""

from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch.utils.data import TensorDataset, random_split
from torchvision.datasets import MNIST
from torchvision.transforms.functional import pil_to_tensor


# 训练、整批评估和单图推理都从这里进入模型。传入 0～255 的 uint8 像素，避免提前除以 255。
def inputs(images: torch.Tensor, name: str) -> torch.Tensor:
    """[B, 28, 28] 字节图像 → [B, 1, 28, 28] 浮点输入。"""
    # 第 0 维保留批次，第 1 维插入灰度通道。uint8 转浮点会产生新张量，后续原地运算复用这块空间。
    x = images.unsqueeze(1).float().div_(255)
    # 旧 MLP 只做了 ToTensor，两个 CNN 则使用了训练集的均值和标准差。
    if name != "mlp":
        # 先减均值、再除标准差，此处的统计量以 0～1 的像素为基准。黑色背景因此约为 −0.424。
        x.sub_(0.1307).div_(0.3081)
    return x


def mnist(root: Path, train: bool, download: bool = False) -> TensorDataset:
    # train=True 读取官方 60,000 张训练图，False 读取另存的 10,000 张测试图。缺数据时才需显式允许下载。
    dataset = MNIST(root, train=train, download=download)
    # 直接读取原始张量，省去每轮逐张转 PIL、调整尺寸再转回张量的开销。
    # TensorDataset 用同一个下标取出图片和整数标签。打乱样本时要保持这两者一一对应。
    return TensorDataset(dataset.data, dataset.targets)


def split_train(dataset, seed: int):
    """固定随机划分，只在官方训练集内选验证样本。"""
    # 先划分再限制样本数。默认取出 6,000 张作验证，选权重时无需查看官方测试集。
    validation = len(dataset) // 10
    return random_split(
        dataset,
        [len(dataset) - validation, validation],
        # 给划分单独的随机数生成器。固定种子后，即使模型初始化消耗了随机数，划分也不会跟着变化。
        generator=torch.Generator().manual_seed(seed),
    )


def read_sample(path: Path) -> torch.Tensor:
    """采集时已处理过的图片保留原构图，避免再次居中改变分布。"""
    with Image.open(path) as image:
        # L 模式只保留一个灰度通道。采样器已完成黑底亮字转换，这条路径跳过自动反色和裁边。
        gray = image.convert("L").resize((28, 28), Image.Resampling.LANCZOS)
        # pil_to_tensor 保留原始像素值。[0] 去掉灰度通道，使单张样本与 MNIST 的 [28, 28] 一致。
        return pil_to_tensor(gray)[0]


def samples(root: Path) -> TensorDataset:
    """读取采样器写入的黑底亮字 PNG，允许只采集了部分数字。"""
    images, labels = [], []
    for label in range(10):
        # 按类别再按文件名遍历，方便复现错例顺序。--limit 截取前几张时可能只覆盖最小的几个类别。
        for path in sorted((root / str(label)).glob("*.png")):
            images.append(read_sample(path))
            # 直接采用目录名，避免只有 3/ 和 7/ 时被重编号成 0 和 1。
            labels.append(label)
    if not images:
        raise ValueError(f"未找到样本，请检查 {root}/数字/*.png")
    # 图片在新维度上堆成 [N, 28, 28]，标签成为 [N] 的整数张量，可直接用作交叉熵的目标。
    return TensorDataset(torch.stack(images), torch.tensor(labels))


def prepare_digit(image: Image.Image) -> torch.Tensor:
    """裁剪单个数字，保持宽高比，在 28×28 画布上按墨迹重心居中。"""
    # 照片可能只在 EXIF 中记录旋转方向。先校正朝向，再把透明像素与白色背景合成，避免出现黑块。
    rgba = ImageOps.exif_transpose(image).convert("RGBA")
    gray = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("L")
    # 在增强对比度之前排除空白或极浅的图片，否则轻微噪声也会被放大成“笔画”。
    low, high = gray.getextrema()
    if high - low < 25:
        raise ValueError("未检测到清晰的笔迹")
    # 用四周亮度判断背景，兼容纸面黑字和黑板白字。
    # 只在缩略图上估计背景，裁剪仍用原分辨率。此方法假设边缘以背景为主，数字贴边时可能误判。
    border = gray.resize((32, 32))
    edges = [border.getpixel((i, j)) for i in range(32) for j in (0, 31)]
    edges += [border.getpixel((j, i)) for i in range(32) for j in (0, 31)]
    # 边缘偏亮说明纸面比笔迹亮。反色后所有入口都以亮像素表示墨迹。
    if sum(edges) / len(edges) > (low + high) / 2:
        gray = ImageOps.invert(gray)
    # 先拉伸灰度范围，再把低于 70 的弱响应归零，减少阴影对边界框的影响。保留其余像素的灰度。
    gray = ImageOps.autocontrast(gray)
    gray = gray.point(lambda p: p if p >= 70 else 0)
    # getbbox() 包围所有非零像素。假设画面仅有一个数字，多个数字会一起被裁进同一张图。
    crop = gray.crop(gray.getbbox())
    # 以长边为准缩到 20 像素，为 28×28 画布留出平移空间。短边至少保留 1 像素，避免细竖线被舍成 0。
    scale = 20 / max(crop.size)
    size = tuple(max(1, round(d * scale)) for d in crop.size)
    crop = crop.resize(size, Image.Resampling.LANCZOS)
    ink = pil_to_tensor(crop)[0].float()
    # 重心公式要除以总亮度。若细笔画缩放后完全消失，应先提示用户重新书写。
    if not ink.sum():
        raise ValueError("笔迹过细，请使用更粗的笔")

    # 限制平移范围，防止重心偏在一侧时裁掉另一侧的笔画。
    def offset(mass):
        # 每行或每列的亮度之和充当质量，坐标的加权平均就是重心。
        # 画布坐标为 0～27，目标中心在 13.5。返回的是裁剪图左上角应放置的整数坐标。
        center = (mass * torch.arange(len(mass))).sum() / mass.sum()
        return max(0, min(28 - len(mass), round(13.5 - center.item())))

    canvas = Image.new("L", (28, 28))
    # 沿行求和得到每一列的质量（x），沿列求和得到每一行的质量（y）。PIL 的粘贴坐标按 (x, y) 排列。
    canvas.paste(crop, (offset(ink.sum(0)), offset(ink.sum(1))))
    return pil_to_tensor(canvas)[0]
