"""按文件读取 MNIST。训练和验证只打开 train 开头的两个文件。"""

from pathlib import Path

import torch
from torch.utils.data import TensorDataset, random_split
from torchvision.datasets.mnist import read_image_file, read_label_file

ROOT = Path(__file__).resolve().parent
RAW = ROOT.parent / "MNIST" / "data" / "MNIST" / "raw"
MEAN, STD = 0.1307, 0.3081
BLACK = -MEAN / STD
SPLIT_SEED = 42


def inputs(images):
    return images.unsqueeze(1).float().div_(255).sub_(MEAN).div_(STD)


def _read(raw, prefix, expected):
    images = read_image_file(str(raw / f"{prefix}-images-idx3-ubyte"))
    labels = read_label_file(str(raw / f"{prefix}-labels-idx1-ubyte"))
    if images.shape != (expected, 28, 28) or labels.shape != (expected,):
        raise ValueError(f"{prefix} 应有 {expected} 张 28×28 图片及对应标签")
    return TensorDataset(images, labels)


def training_split(raw=RAW):
    # 独立的生成器让不同初始化的网络使用同一份留出集。
    dataset = _read(raw, "train", 60000)
    generator = torch.Generator().manual_seed(SPLIT_SEED)
    n_val = len(dataset) // 10
    return random_split(dataset, [len(dataset) - n_val, n_val], generator=generator)


def test_set(raw=RAW):
    return _read(raw, "t10k", 10000)
