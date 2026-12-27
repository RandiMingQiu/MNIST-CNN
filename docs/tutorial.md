# 动手教程：一次预测为什么会出错？

先按 [README](../README.md) 装好依赖。命令都从仓库根目录运行。Python 代码块可在 `python` 交互环境逐段试验，切换到命令行前用 `exit()` 退出。

## 1. 看懂第一个 batch

先猜一猜，传入 4 张图片时，模型会返回 4 个数字，还是 40 个分数？

```python
from torch.utils.data import DataLoader
from MNIST.digits.data import inputs, mnist
from MNIST.digits.models import ROOT, CNN

dataset = mnist(ROOT / "data", train=True)
images, labels = next(iter(DataLoader(dataset, batch_size=4)))
x = inputs(images, "cnn")
print(images.shape, images.dtype)   # torch.Size([4, 28, 28]) torch.uint8
print(x.shape, x.dtype)             # torch.Size([4, 1, 28, 28]) torch.float32
print(labels.tolist())             # [5, 0, 4, 1]
model = CNN()
print(model(x).shape)              # torch.Size([4, 10])
```

`Dataset` 决定一条数据是什么。`DataLoader` 负责分批、打乱与迭代。这里先组装一批原始像素，再统一转换成浮点数。`x` 的四个维度依次表示批大小、通道数、高度、宽度。灰度图只有一个通道。

每张图对应 10 个原始分数，称为 logits。第 0 列代表数字 0，以此类推。此处刚初始化的网络还没有学习，先观察形状。改成 `batch_size=1`，输出仍应是 `[1, 10]`。

**自己试**　把 `images[0]` 交给 `inputs` 会缺少 batch 维。写成 `images[:1]` 就能保留这一维。比较两者的 `shape`。

## 2. 比较 [MLP 与 CNN](../MNIST/digits/models.py)

MLP 把每张图片拉平为 784 个数再经过两个线性层。`flatten(1)` 从维度 1 开始展开，保留维度 0，因此最后一批即使只有 3 张也能工作。

CNN 先用局部卷积核寻找笔画，再通过池化缩小空间尺寸。本项目的卷积步长为 1，不补零，所以 3×3 卷积让每边减少 2 个像素。2×2 池化将每边长度除以 2 并向下取整。

| 层 | 每张图的输出 | 怎么得到 |
| --- | --- | --- |
| 输入 | 1 × 28 × 28 | 黑底亮字 |
| 卷积 1 → ReLU → 池化 | 10 × 13 × 13 | 28 → 26 → 13 |
| 卷积 2 → ReLU → 池化 | 20 × 5 × 5 | 13 → 11 → 5 |
| 展平 | 500 | 20 × 5 × 5 |
| 全连接层 | 256 → 128 → 10 | 最后一层直接给出 logits |

**自己试**　如果输入是 32×32，两次卷积和池化后会得到 20×6×6。此时 `fc1` 仍期待 500 个输入，会出现矩阵形状错误。这就是在输入端统一图片尺寸的原因。

## 3. 用一个 batch 理解反向传播

```bash
python MNIST/代码默写.py
```

在 [练习脚本](../MNIST/代码默写.py) 里，找到下面这五行，先解释每一步再尝试默写。

```python
optimizer.zero_grad()                            # 清除上轮累积的梯度
logits = model(x)                                # 前向传播
loss = nn.functional.cross_entropy(logits, labels)
loss.backward()                                  # 计算梯度
optimizer.step()                                 # 根据梯度更新参数
```

交叉熵衡量正确类别得到的概率有多小。模型若给十个类别相同分数，单样本损失是 `-ln(0.1) ≈ 2.303`。PyTorch 的交叉熵直接接收 logits，不要先加 softmax。只有展示预测分数时才需要转为概率。分数高也可能预测错，特别是背景复杂的照片。

**检查点**　把 `optimizer.step()` 临时注释掉再运行。即使已经执行 `backward()`，脚本输出的最大权重变化也应为 0。恢复这一行后再次观察。练习不会改动磁盘权重。

## 4. 从零训练并选择权重

先试一次小实验，再做一次完整训练。`--limit` 只用于检查流程，少量样本的分数不能代表模型表现。

```bash
python -m MNIST train --model mlp --limit 256 --epochs 1
python -m MNIST train --model cnn --epochs 5 --seed 42 --device cpu --out runs/lesson
python -m MNIST evaluate --model cnn --weights runs/lesson/best.pth --device cpu
```

训练使用带动量的 SGD，默认批大小 64、学习率 0.01、动量 0.9。官方训练集的 60,000 张图按固定种子划成 54,000 张训练图和 6,000 张验证图。先用验证损失选择权重，实验方案确定后再用独立的 10,000 张官方测试图做最终评估。

| 文件 | 查看什么 |
| --- | --- |
| `config.json` | 本次参数、设备、种子和 PyTorch 版本 |
| `history.json`、`loss.png` | 每轮指标与损失曲线 |
| `best.pth` | 验证损失最低的权重 |
| `last.pth` | 最近完成一轮的权重 |
| 评估目录下的 `metrics.json`、`evaluation.png` | 准确率、损失、混淆矩阵和错例 |

一次实际 CPU 运行的结果如下。环境为 Python 3.12、PyTorch 2.8.0+cpu、torchvision 0.23.0+cpu，计算线程数为 2。硬件和并行算法会影响结果，固定种子无法保证不同机器上数值完全一致。

| 轮次 | 训练损失 | 验证损失 | 验证准确率 |
| ---: | ---: | ---: | ---: |
| 1 | 0.4406 | 0.0934 | 97.17% |
| 2 | 0.1129 | 0.0684 | 98.15% |
| 3 | 0.0839 | 0.0684 | 98.22% |
| **4** | 0.0686 | **0.0514** | **98.65%** |
| 5 | 0.0561 | 0.0516 | 98.60% |

![训练损失逐轮下降，验证损失在最后一轮略有上升](training-loss.png)

第 5 轮的训练损失更低，验证损失却略有回升。因此选择第 4 轮权重，最终测试结果为 **9,870 / 10,000**。README 中 98.99% 来自仓库原有 CNN，训练历史不同。

为什么有时验证损失更低？训练阶段开启 Dropout，且一轮中的早期样本用的是更新前的参数。验证在整轮结束后进行，用 `model.eval()` 关闭 Dropout，再用 `torch.inference_mode()` 省去梯度记录。这两个操作作用不同。

**自己试**　创建两个不同的输出目录，只改变 `--lr`，比较验证曲线。第二次训练要保持相同的 `--seed`，这样划分一致。若用 `--weights` 热启动，优化器和轮次会重新初始化。只有能确认初始权重未见过本次验证集时，验证结果才适合作为独立依据。

## 5. 从错误反推改进方向

```bash
python -m MNIST evaluate --model cnn --out runs/inspect
```

打开 `runs/inspect/evaluation.png`。对角线是预测正确的数量。真实为 4、预测为 9 的格子是 7，反过来真实为 9、预测为 4 的格子是 5。右边只展示前 12 张错例，完整统计在左边。

```python
import json
from pathlib import Path

metrics = json.loads(Path("runs/inspect/metrics.json").read_text(encoding="utf-8"))
matrix = metrics["confusion_matrix"]
for digit, row in enumerate(matrix):
    if sum(row):
        print(digit, f"召回率 {row[digit] / sum(row):.2%}")
```

**自己试**　找出召回率最低的类别。看错例时，把“笔迹本身难以区分”和“裁剪、光照导致细节丢失”分开记录，前者可尝试增加不同笔迹，后者先检查输入预览。

## 6. 用新笔迹检验微调

摄像头需要桌面环境。先执行 `python -m pip install -r requirements-camera.txt`。如果没有摄像头，可以先用 `python -m MNIST draw`，或用本文末尾的回放实验。

```bash
python -m MNIST camera --mode preview
python -m MNIST camera --mode capture --samples captures/train
python -m MNIST camera --mode capture --samples captures/holdout
```

每条命令会打开一个窗口，按 `q` 退出后再运行下一条。采集时把**白纸黑字**放在绿色方框内，观察右上角 28×28 预览，按真实数字键保存。分别写 0–9，每个数字多写几遍。第二次采集请重新书写，最好换人或换纸张，避免把同一张纸的相邻视频帧分到两组。

```bash
python -m MNIST finetune --samples captures/train --lr 0.001 --epochs 3 --out runs/mine
python -m MNIST evaluate --samples captures/holdout
python -m MNIST evaluate --samples captures/holdout --weights runs/mine/last.pth
python -m MNIST camera --weights runs/mine/last.pth
```

微调默认从仓库普通 CNN 开始，使用小学习率更新全模型。微调样本少，不自动划分验证集，只写 `last.pth`。先固定训练方案，再比较两次留出集评估。若要反复调参，另外留出验证样本。最后还可以评估官方测试集，确认对新笔迹的适应有没有影响原来的识别能力。

仓库里已有的采样图片是黑底亮字 PNG。`--samples` 按父目录数字读取标签，`--sample` 读取单张已处理图片，二者都保留原构图。普通照片用 `--image`，会自动判断背景、裁边并按墨迹重心居中。每张只放一个数字，暂不支持连续数字串。

```bash
python -m MNIST evaluate --model cnn --samples MNIST/MNIST_Pro_digits
python -m MNIST evaluate --model pro --samples MNIST/MNIST_Pro_digits
```

两次回放分别识别对 19 张和 61 张。这个差距提出了一个可以验证的问题：微调版学会了新的笔迹，还是记住了有限样本里的边框和背景？用上面的独立采集实验再做判断。
