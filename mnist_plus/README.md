# MNIST 卷积网络实验

[简短报告](REPORT.md) · [一页 PDF](REPORT.pdf)

原 CNN 为 98.99%，第一轮为 99.62%，第二轮按验证集选出的方案为 **99.73%**。以下图片列出最终方案在官方测试集上的全部 27 张错例。

![全部错图，按测试集下标排列，数字由真实标签指向预测](results/errors.png)

[验证集的全部候选方案](results/selection.json) · [测试集混淆矩阵和错例编号](results/test.json) · [训练代码](train.py) · [权重](weights/)

## 复现结果

在仓库根目录运行下面的命令。环境为 Python 3.12、PyTorch 2.8.0 CPU 版，原项目的虚拟环境可以直接用。新环境先运行 `python -m pip install -r mnist_plus/requirements.txt`。

```bash
python -m mnist_plus evaluate
python -m mnist_plus predict --index 18
python -m mnist_plus predict --sample MNIST/MNIST_Pro_digits/0/1770540804923.png
```

`evaluate` 读 [selection.json](results/selection.json) 记录的组合，加载前核对每份权重的 SHA-256。想把这次结果另存一份，加 `--out runs/recheck.json`。`predict --sample` 只接收 28×28 的黑底亮字图片。相机原图需要先裁出一个数字。上面这张自采的 0 会被新模型认成 2，MNIST 测试集的准确率不能直接套用到相机画面。

所有实验代码都放在 `mnist_plus/` 里，不修改 `python -m MNIST` 的默认模型。单独下载该目录时，在它的上一级运行命令。若数据另存，给命令加 `--raw 路径`，指向解压后的 IDX 文件夹，默认为 `MNIST/data/MNIST/raw`。

## 数据和选模型的顺序

1. [data.py](data.py) 按文件名读取 `train-images-idx3-ubyte` 和 `train-labels-idx1-ubyte`，用独立的随机数生成器和种子 42 划分 54,000 张训练图、6,000 张验证图。四次训练的图片下标完全相同，初始化和打乱顺序各自独立。
2. 只对训练图做随机变换。每轮结束后，关闭 Dropout，固定批归一化统计量，用原始验证图算平均交叉熵。每个模型保留验证损失最低的那一轮。
3. [inference.py](inference.py) 在同一批验证图上比较 15 种非空模型组合，每种分别用 1、5、9 个视图。共 45 项，先按答对数排序，同分时选交叉熵更低的方案。选出后保存模型名、视图数和权重摘要。
4. `evaluate` 用固定方案读取 `t10k` 开头的两份文件。每张图都算一次结果，不剔除难例，不改标签，不根据错例训练或调整组合。

验证集参与了选模型。判断泛化表现时应看单独报告的测试集成绩。原项目的历史 CNN 只用来比较成绩，没有拿它的权重做初始化。

## 四次训练

| 训练记录 | 网络 | 随机种子 | 训练轮数 | 选中的轮次 | 验证集答对数 |
| --- | --- | ---: | ---: | ---: | ---: |
| [affine](results/affine.json) | CNNPlus | 42 | 18 | 17 | 5,974 / 6,000 |
| [elastic](results/elastic.json) | CNNPlus | 2026 | 15 | 13 | 5,963 / 6,000 |
| [wide](results/wide.json) | WideKernel | 314 | 20 | 19 | 5,971 / 6,000 |
| [deep](results/deep.json) | DeepCNN | 1801 | 36 | 27 | 5,973 / 6,000 |

[network.py](network.py) 中的 CNNPlus 有四层 3×3 卷积，三次最大池化后还剩 80 张 3×3 特征图，展平成 720 个数再分类。WideKernel 的前两层改用步长为 2 的 5×5 卷积，后面接三层 3×3 卷积，没有最大池化。两个网络各有 60,698 和 181,522 个可训练参数。

`affine` 和 `wide` 对每张训练图单独抽取旋转角、平移量、切变和缩放系数。`elastic` 还会在 4×4 的控制点上生成随机偏移，用双三次插值把位移扩展到整张图。这一组同时换了随机种子和训练轮数，不能把分数差异完全归因于局部变形。

前三组都用 AdamW、批大小 256、初始学习率 0.003、权重衰减 0.01。每批更新后按余弦曲线调整学习率，最终降至 0.00006。每轮有 211 批，最后一批是 240 张，统计损失时按实际张数加权。

第二轮的 [DeepCNN](train_ema.py) 有 218,266 个可训练参数。第一层 5×5 卷积后只做一次最大池化，再连续做五次 3×3 卷积。约八分之一的训练图保留原始像素。AdamW 的学习率用 OneCycleLR 先升到 0.003 再降到 0.000025。每次更新后，程序用指数移动平均同步一份平滑权重，衰减系数上限为 0.995。每轮只验证平滑权重，用验证损失最低的一份参加组合比较。

![四个模型的逐轮验证结果](results/validation.png)

## 如何合并预测

1 个视图只用原图。5 个视图再加入上、下、左、右各平移 1 像素的结果。9 个视图另外加入正负 5° 的旋转，以及采样网格系数 0.94 和 1.06 的缩放。所有变换都用黑色补边。

每个视图输出 10 个原始分数。先在同一模型的各视图间求平均，再在模型间求平均，取分数最高的类别。这样即使只有两个模型，意见不一致时也有可比较的分数。`predict` 为了显示前三名才调用 softmax。

最终采用 **affine + elastic + deep**，每张图取 **5 个视图**，在 6,000 张验证图中答对 5,981 张。每张图需要计算 15 组网络输出。下表是各方案在验证集上的错例数。同一行的权重完全相同。

| 网络 | 原图 | 5 个视图 | 9 个视图 |
| --- | ---: | ---: | ---: |
| affine + elastic + deep | 22 | 19 | 21 |
| affine + deep | 23 | 21 | 23 |
| elastic + deep | 23 | 21 | 24 |
| affine + elastic | 26 | 23 | 22 |
| affine + wide + deep | 26 | 22 | 23 |
| affine + elastic + wide + deep | 24 | 23 | 23 |
| affine + elastic + wide | 24 | 23 | 24 |
| elastic + wide | 30 | 23 | 25 |
| elastic + wide + deep | 26 | 23 | 25 |
| affine | 26 | 25 | 28 |
| affine + wide | 25 | 26 | 26 |
| wide + deep | 27 | 25 | 26 |
| deep | 27 | 25 | 25 |
| wide | 29 | 26 | 28 |
| elastic | 37 | 34 | 33 |

第一轮用前三个网络比较了 21 种方案。第二轮加入 DeepCNN 后，沿用第一轮的验证规则。两轮的测试数字来自同一份官方测试集。第一轮的 [验证记录](results/round1/selection.json)、[测试记录](results/round1/test.json) 和 [错例图](results/round1/errors.png) 均保留。

## 加更多视图有用吗

在第二轮选定三个网络后，只用验证集又试了五种处理方式。原图加四个方向平移 1 像素错了 19 张。再加四个对角方向错 21 张，改成半像素平移错 25 张。把旋转和缩放也算进去的三组分别错 21、23、25 张。没有一组同时降低错例数和损失，保留原方案，没有用这五组重测测试集。

[逐组结果](results/views.json) 可用 `python -m mnist_plus.compare_views --out runs/views.json` 复核。只需训练数据文件和本目录里的权重。

## 从头训练

下面四条训练命令都可以在没有测试集文件的环境里运行。每个输出目录需使用新名字，避免覆盖上次训练。换设备或 PyTorch 版本时，浮点数和最优轮次都可能变化。

```bash
python -m mnist_plus.train affine --out runs/affine
python -m mnist_plus.train elastic --out runs/elastic
python -m mnist_plus.train wide --out runs/wide
python -m mnist_plus.train_ema --out runs/deep
```

把四份新权重放在一起。下面这段 Python 可以保存到根目录再运行。

```python
from pathlib import Path
from shutil import copyfile

dest = Path("runs/new-weights")
dest.mkdir()
for name in ("affine", "elastic", "wide", "deep"):
    # 每个目录的 best.pth 都按验证损失选出，和最后一轮未必相同。
    copyfile(Path("runs") / name / "best.pth", dest / f"{name}.pth")
```

用这四份权重重新做验证，最后再看测试成绩。

```bash
python -m mnist_plus select --weights runs/new-weights --out runs/selection.json
python -m mnist_plus evaluate --weights runs/new-weights --selection runs/selection.json --out runs/test.json
python -m unittest mnist_plus.test_experiment -v
```

要复核第一轮，可以用 `python -m mnist_plus evaluate --selection mnist_plus/results/round1/selection.json`。重新比较前三个网络时，用 `select --first-round`。

## 论文里哪些做法值得试

- Cireșan 等，[High-Performance Neural Networks for Visual Object Classification](https://arxiv.org/pdf/1102.0183#page=6)，2011，第 4.1 节。作者在训练时组合仿射和弹性变形。文中按验证结果选出的网络测试错误率为 0.35%，训练期间出现过的最低测试错误率为 0.27%。本实验借用了两类变形，另留 6,000 张图选权重。
- Cireșan、Meier 和 Schmidhuber，[Multi-column Deep Neural Networks for Image Classification](https://arxiv.org/pdf/1202.2745#page=5)，2012，第 3.1 节、表 1。35 个网络组合后错 23 张，准确率 99.77%。第一轮实验用三份独立训练的参数，比较单模型与组合结果。论文还提到断笔和标签疑点，这里一律保留官方标签。
- An 等，[An Ensemble of Simple Convolutional Neural Network Models for MNIST Digit Recognition](https://arxiv.org/pdf/2008.10400#page=5)，2020，第 3.1 节、表 3。作者对比了不同卷积核大小的网络。最佳组合报告 99.91%，但第 4–5 页写明用测试准确率选过权重和组合。这里借鉴了不同卷积核搭配的思路，所有选择都在验证集上做。论文第 3 页的参数移动平均也是第二轮训练的参考。

这些数字使用的模型数量、训练轮数和选择规则各不相同。它们可以用来设计实验，不能当作这份代码的成绩或准确率上限。
