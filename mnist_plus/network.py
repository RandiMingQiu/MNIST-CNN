"""加深卷积网络。只有训练时才对每张图随机做仿射变换。"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .data import BLACK


def block(in_channels, out_channels, pool):
    # 在池化之后做批归一化，统计量对应下一层实际收到的特征。
    layers = [nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)]
    if pool:
        layers.append(nn.MaxPool2d(2))
    layers.extend([nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)])
    return nn.Sequential(*layers)


class CNNPlus(nn.Module):
    def __init__(self):
        super().__init__()
        # 先保留 7×7 的位置关系做两次卷积，再缩到 3×3。
        self.features = nn.Sequential(
            block(1, 16, True),
            block(16, 32, True),
            block(32, 48, False),
            block(48, 80, True),
        )
        self.classifier = nn.Sequential(nn.Flatten(1), nn.Dropout(0.15), nn.Linear(80 * 3 * 3, 10))

    def forward(self, x):
        return self.classifier(self.features(x))


def augment(x, *, elastic=False):
    """x 是已标准化的 [B, 1, 28, 28]，每张图独立抽取角度、缩放、切变和平移。"""
    # affine_grid 给的是从输出网格到输入图像的采样位置。28 个像素占满 [-1, 1]。
    angle, sx, sy, shear, dx, dy = torch.rand(6, len(x), device=x.device).mul_(2).sub_(1)
    angle = angle * math.radians(10)
    c, s = angle.cos(), angle.sin()
    matrix = torch.stack(
        [c + sx * 0.10, -s + shear * 0.12, dx / 8, s, c + sy * 0.10, dy / 8], dim=1
    ).view(-1, 2, 3)
    grid = F.affine_grid(matrix, x.shape, align_corners=False)
    if elastic:
        # 在 4×4 的控制点上随机挪动笔画，再插值到整张图。
        # 每个方向的标准差约 0.8 像素，邻近像素一起移动，笔画不会突然断开。
        offsets = torch.randn(len(x), 2, 4, 4, device=x.device) * (0.8 / 14)
        displacement = F.interpolate(
            offsets, size=x.shape[-2:], mode="bicubic", align_corners=False
        )
        grid = grid + displacement.permute(0, 2, 3, 1)
    # 网格外默认填 0。先把黑底移到 0 再采样，防止标准化后的图片出现灰边。
    return F.grid_sample(x - BLACK, grid, align_corners=False) + BLACK


class WideKernel(nn.Module):
    """前两层换用步长为 2 的 5×5 卷积，保留更多通道。"""

    def __init__(self):
        super().__init__()
        layers = []
        # 28 → 14 → 7 → 7 → 5 → 3。通过步长和不补边的卷积缩小特征图。
        for src, dst, size, stride, pad in (
            (1, 24, 5, 2, 2),
            (24, 48, 5, 2, 2),
            (48, 64, 3, 1, 1),
            (64, 80, 3, 1, 0),
            (80, 96, 3, 1, 0),
        ):
            layers.extend(
                [
                    nn.Conv2d(src, dst, size, stride=stride, padding=pad, bias=False),
                    nn.BatchNorm2d(dst),
                    nn.GELU(),
                ]
            )
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.Flatten(1), nn.Dropout(0.1), nn.Linear(96 * 3 * 3, 10))

    def forward(self, x):
        return self.classifier(self.features(x))


# 名称对应模型类、初始化种子、轮数与 CPU 线程数。划分种子统一为 42。
RECIPES = {
    "affine": (CNNPlus, 42, 18, 2),
    "elastic": (CNNPlus, 2026, 15, 1),
    "wide": (WideKernel, 314, 20, 2),
}


class DeepCNN(nn.Module):
    """把最后两次降采样换成连续卷积，分类前保留空间位置。"""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 5, bias=False),  # 28 → 24
            nn.MaxPool2d(2),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),  # 12
            nn.Conv2d(16, 32, 3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),  # 10
            nn.Conv2d(32, 48, 3, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),  # 8
            nn.Conv2d(48, 64, 3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),  # 6
            nn.Conv2d(64, 96, 3, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),  # 4
            nn.Conv2d(96, 128, 3, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),  # 2
        )
        self.classifier = nn.Sequential(nn.Flatten(1), nn.Linear(512, 10))

    def forward(self, x):
        return self.classifier(self.features(x))
