"""数据在 CPU 上保留 uint8，到训练或推理时统一按批转换。"""

from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch.utils.data import TensorDataset, random_split
from torchvision.datasets import MNIST
from torchvision.transforms.functional import pil_to_tensor


def inputs(images: torch.Tensor, name: str) -> torch.Tensor:
    """[B, 28, 28] 字节图像 → [B, 1, 28, 28] 浮点输入。"""
    x = images.unsqueeze(1).float().div_(255)
    # 旧 MLP 只做了 ToTensor，两个 CNN 则使用了训练集的均值和标准差。
    if name != "mlp":
        x.sub_(0.1307).div_(0.3081)
    return x


def mnist(root: Path, train: bool, download: bool = False) -> TensorDataset:
    dataset = MNIST(root, train=train, download=download)
    # 直接读取原始张量，省去每轮逐张转 PIL、调整尺寸再转回张量的开销。
    return TensorDataset(dataset.data, dataset.targets)


def split_train(dataset, seed: int):
    """固定随机划分，只在官方训练集内选验证样本。"""
    validation = len(dataset) // 10
    return random_split(
        dataset,
        [len(dataset) - validation, validation],
        generator=torch.Generator().manual_seed(seed),
    )


def read_sample(path: Path) -> torch.Tensor:
    """采集时已处理过的图片保留原构图，避免再次居中改变分布。"""
    with Image.open(path) as image:
        gray = image.convert("L").resize((28, 28), Image.Resampling.LANCZOS)
        return pil_to_tensor(gray)[0]


def samples(root: Path) -> TensorDataset:
    """读取采样器写入的黑底亮字 PNG，允许只采集了部分数字。"""
    images, labels = [], []
    for label in range(10):
        for path in sorted((root / str(label)).glob("*.png")):
            images.append(read_sample(path))
            # 直接采用目录名，避免只有 3/ 和 7/ 时被重编号成 0 和 1。
            labels.append(label)
    if not images:
        raise ValueError(f"未找到样本，请检查 {root}/数字/*.png")
    return TensorDataset(torch.stack(images), torch.tensor(labels))


def prepare_digit(image: Image.Image) -> torch.Tensor:
    """裁剪单个数字，保持宽高比，在 28×28 画布上按墨迹重心居中。"""
    rgba = ImageOps.exif_transpose(image).convert("RGBA")
    gray = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("L")
    low, high = gray.getextrema()
    if high - low < 25:
        raise ValueError("未检测到清晰的笔迹")
    # 用四周亮度判断背景，兼容纸面黑字和黑板白字。
    border = gray.resize((32, 32))
    edges = [border.getpixel((i, j)) for i in range(32) for j in (0, 31)]
    edges += [border.getpixel((j, i)) for i in range(32) for j in (0, 31)]
    if sum(edges) / len(edges) > (low + high) / 2:
        gray = ImageOps.invert(gray)
    gray = ImageOps.autocontrast(gray)
    gray = gray.point(lambda p: p if p >= 70 else 0)
    crop = gray.crop(gray.getbbox())
    scale = 20 / max(crop.size)
    size = tuple(max(1, round(d * scale)) for d in crop.size)
    crop = crop.resize(size, Image.Resampling.LANCZOS)
    ink = pil_to_tensor(crop)[0].float()
    if not ink.sum():
        raise ValueError("笔迹过细，请使用更粗的笔")

    # 限制平移范围，防止重心偏在一侧时裁掉另一侧的笔画。
    def offset(mass):
        center = (mass * torch.arange(len(mass))).sum() / mass.sum()
        return max(0, min(28 - len(mass), round(13.5 - center.item())))

    canvas = Image.new("L", (28, 28))
    canvas.paste(crop, (offset(ink.sum(0)), offset(ink.sum(1))))
    return pil_to_tensor(canvas)[0]
