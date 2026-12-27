"""数据在 CPU 上保留 uint8，到训练或推理时统一按批转换。"""

from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch.utils.data import TensorDataset, random_split
from torchvision.datasets import MNIST
from torchvision.transforms.functional import pil_to_tensor


# 这里接收 0～255 的 uint8 图。如果调用前已除过 255，笔画和背景的差异会再缩小 255 倍。
def inputs(images: torch.Tensor, name: str) -> torch.Tensor:
    """[B, 28, 28] 字节图像 → [B, 1, 28, 28] 浮点输入。"""
    # 维度 1 留给灰度通道。float() 从字节图新建张量，后面的原地运算不会改到原图。
    x = images.unsqueeze(1).float().div_(255)
    # 这三份权重训练时的预处理不同。MLP 只做缩放，CNN 和 pro 还做标准化。
    if name != "mlp":
        # 这两个统计量按 0～1 的像素算。代入黑色的 0，结果约为 −0.424。
        x.sub_(0.1307).div_(0.3081)
    return x


def mnist(root: Path, train: bool, download: bool = False) -> TensorDataset:
    # train=True 读 60,000 张训练图，False 读另存的 10,000 张测试图。
    dataset = MNIST(root, train=train, download=download)
    # 直接取原始张量，省去每轮逐张转成 PIL 再转回来的开销。
    # TensorDataset 用同一下标取图片和标签，打乱顺序时两者仍然配对。
    return TensorDataset(dataset.data, dataset.targets)


def split_train(dataset, seed: int):
    """固定随机划分，只在官方训练集内选验证样本。"""
    # 先从 60,000 张里留出 6,000 张作验证。--limit 在划分之后才生效。
    validation = len(dataset) // 10
    return random_split(
        dataset,
        [len(dataset) - validation, validation],
        # 划分单独用一个生成器，换模型时即使初始化消耗的随机数不同，验证集也不会变。
        generator=torch.Generator().manual_seed(seed),
    )


def read_sample(path: Path) -> torch.Tensor:
    """采集时已处理过的图片保留原构图，避免再次居中改变分布。"""
    with Image.open(path) as image:
        # 采样器已经反过色、裁过边了。这里仅转成灰度图并统一尺寸。
        gray = image.convert("L").resize((28, 28), Image.Resampling.LANCZOS)
        # pil_to_tensor 保留字节值。[0] 去掉单通道维，让一张图的形状和 MNIST 一样。
        return pil_to_tensor(gray)[0]


def samples(root: Path) -> TensorDataset:
    """读取采样器写入的黑底亮字 PNG，允许只采集了部分数字。"""
    images, labels = [], []
    for label in range(10):
        # 按数字、文件名排序。加 --limit 后可能只读到头几个类别。
        for path in sorted((root / str(label)).glob("*.png")):
            images.append(read_sample(path))
            # 目录名就是标签。只有 3/ 和 7/ 时也得保留 3 和 7，不能从 0 重新编号。
            labels.append(label)
    if not images:
        raise ValueError(f"未找到样本，请检查 {root}/数字/*.png")
    # 堆叠后图片为 [N, 28, 28]，整数标签为 [N]。
    return TensorDataset(torch.stack(images), torch.tensor(labels))


def prepare_digit(image: Image.Image) -> torch.Tensor:
    """裁剪单个数字，保持宽高比，在 28×28 画布上按墨迹重心居中。"""
    # 手机照片的朝向可能只写在 EXIF 里。校正后把透明区域填白，以免误当成黑色笔迹。
    rgba = ImageOps.exif_transpose(image).convert("RGBA")
    gray = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("L")
    # 先排除空白图，直接拉伸对比度会把纸面上的细小噪点也放大。
    low, high = gray.getextrema()
    if high - low < 25:
        raise ValueError("未检测到清晰的笔迹")
    # 用缩略图的四条边估计背景，后面仍用原图裁剪。
    # 这里假定边缘大部分是背景，数字贴边时可能判断错。
    border = gray.resize((32, 32))
    edges = [border.getpixel((i, j)) for i in range(32) for j in (0, 31)]
    edges += [border.getpixel((j, i)) for i in range(32) for j in (0, 31)]
    # 纸面比字亮时反色，统一成黑底亮字。
    if sum(edges) / len(edges) > (low + high) / 2:
        gray = ImageOps.invert(gray)
    # 拉开明暗差距后去掉低于 70 的阴影，其余笔画保留灰度。
    gray = ImageOps.autocontrast(gray)
    gray = gray.point(lambda p: p if p >= 70 else 0)
    # getbbox() 框住全部非零像素。画面里有两个字时，它们也会被裁进同一张图。
    crop = gray.crop(gray.getbbox())
    # 长边取 20，余下 8 个像素用来调位置。短边至少留 1 个像素，细竖线才不会被舍掉。
    scale = 20 / max(crop.size)
    size = tuple(max(1, round(d * scale)) for d in crop.size)
    crop = crop.resize(size, Image.Resampling.LANCZOS)
    ink = pil_to_tensor(crop)[0].float()
    # 笔画缩没了，下面算重心时分母就会是 0。
    if not ink.sum():
        raise ValueError("笔迹过细，请使用更粗的笔")

    # 限制左上角的坐标，重心偏向一侧时也要留住另一端的笔画。
    def offset(mass):
        # 把每行或每列的亮度和当作质量，按质量算坐标的加权平均。
        # 画布从 0 数到 27，中心在 13 和 14 之间。
        center = (mass * torch.arange(len(mass))).sum() / mass.sum()
        return max(0, min(28 - len(mass), round(13.5 - center.item())))

    canvas = Image.new("L", (28, 28))
    # PIL 先收 x 再收 y。sum(0) 得到各列的亮度和，sum(1) 得到各行的。
    canvas.paste(crop, (offset(ink.sum(0)), offset(ink.sum(1))))
    return pil_to_tensor(canvas)[0]
