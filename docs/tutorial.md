# 从第一张图到独立训练

[运行准备](../README.md) · [动手实验课](../MNIST实验课.ipynb) · [运行与维护](maintenance.md)

测试集下标 18 的图片标着 3。普通 CNN 选了 8，MLP 选了 3。CNN 在全部测试图上却比 MLP 多答对了 111 张。**本课的目标是亲自复现这组结果，并判断它们能说明什么。**

![下标 18 的原图与 MLP、CNN 的概率分布](prediction-18.png)

## 读这篇教程前

会用 Python 的变量、列表、函数和循环即可。先按 [安装说明](../README.md) 配好环境并跑通 `python -m MNIST predict --index 0`。没有 GPU 或摄像头也能完成前五节。

- **终端命令**以 `python -m MNIST` 或 `python MNIST/` 开头，在项目根目录执行。看到 `>>>` 时先输入 `exit()` 回到终端。
- **Python 代码**可以放进项目根目录的 `practice.py`，保存后运行 `python practice.py`。不要把文件起名为 `torch.py` 或 `MNIST.py`，以免遮住同名模块。
- **练习方法**　先预测输出，再运行，最后只改一个变量。第 3 节有一段可独立运行的完整训练程序。想逐行调试可打开 [配套 Notebook](../MNIST实验课.ipynb)。

| 学习阶段 | 要回答的问题 | 检查点 |
| --- | --- | --- |
| 1–2　数据与网络 | 一张图如何变成十个分数？ | 算出进入 CNN 第一个全连接层的 500 个数 |
| 3　动手实现 | 哪一步改动了权重？ | 写出训练循环，在 512 张验证图上统计答对数 |
| 4–5　完整实验 | 为什么选第 4 轮？哪类最容易漏认？ | 读曲线，独立计算一个数字的召回率 |
| 6　新笔迹 | 微调能不能帮我识别新写的数字？ | 用不同批次采集的样本做前后对照 |

## 1. 看懂第一个 batch

先猜一猜，传入 4 张图片时，模型会返回 4 个数字，还是 40 个分数？

```python
from torch.utils.data import DataLoader
from MNIST.digits.data import inputs, mnist
from MNIST.digits.models import ROOT, CNN

dataset = mnist(ROOT / "data", train=True)
# 保持默认顺序，以便和下面的四个标签核对。
images, labels = next(iter(DataLoader(dataset, batch_size=4)))
x = inputs(images, "cnn")
print(images.shape, images.dtype)   # torch.Size([4, 28, 28]) torch.uint8
print(x.shape, x.dtype)             # torch.Size([4, 1, 28, 28]) torch.float32
print(labels.tolist())             # [5, 0, 4, 1]
# 此处只看形状，随机初始参数尚未学会识别数字。
model = CNN()
print(model(x).shape)              # torch.Size([4, 10])
```

`Dataset` 决定一条数据是什么。`DataLoader` 负责分批、打乱与迭代。这里先组装一批原始像素，再统一转换成浮点数。`x` 的四个维度依次表示批大小、通道数、高度、宽度。灰度图只有一个通道。

每张图对应 10 个原始分数，称为 logits。第 0 列代表数字 0，以此类推。此处刚初始化的网络还没有学习，先观察形状。改成 `batch_size=1`，输出仍应是 `[1, 10]`。

### 一个像素怎么进入模型

同一个像素值 128，先除以 255 得到约 0.502。MLP 用这个值。CNN 还要做 `(0.502 - 0.1307) / 0.3081`，结果约为 1.205。这里用的是 MNIST 训练集的均值和标准差。原始黑色像素在 CNN 中约为 −0.424，因此输入出现负数很正常。

可以在 [data.py](../MNIST/digits/data.py) 的 `inputs` 函数找到这两种处理。不要在传入之前再手动除一次 255，否则整张图的像素会被压缩到极窄的范围。

**自己试**　把 `images[0]` 交给 `inputs` 会缺少 batch 维。写成 `images[:1]` 就能保留这一维。比较两者的 `shape`。

**对照答案**　`images[0].shape` 是 `[28, 28]`，`images[:1].shape` 是 `[1, 28, 28]`。后者经过 `inputs` 变成 `[1, 1, 28, 28]`。两个 1 分别表示一张图和一个通道。

## 2. 比较 MLP 与 CNN

打开 [models.py](../MNIST/digits/models.py)，对照两个类的 `forward` 阅读。`__init__` 定义会重复使用的层，调用 `model(x)` 时 PyTorch 执行 `forward` 中的数据流。

多层感知机（MLP）把每张图片拉平为 784 个数再经过两个线性层。`flatten(1)` 从维度 1 开始展开，保留维度 0，因此最后一批即使只有 3 张也能工作。

卷积神经网络（CNN）先用局部卷积核寻找笔画，再通过池化缩小空间尺寸。本项目的卷积步长为 1，不补零，所以 3×3 卷积让每边减少 2 个像素。2×2 池化将每边长度除以 2 并向下取整。

| 层 | 每张图的输出 | 怎么得到 |
| --- | --- | --- |
| 输入 | 1 × 28 × 28 | 黑底亮字 |
| 卷积 1 → ReLU → 池化 | 10 × 13 × 13 | 28 → 26 → 13 |
| 卷积 2 → ReLU → 池化 | 20 × 5 × 5 | 13 → 11 → 5 |
| 展平 | 500 | 20 × 5 × 5 |
| 全连接层 | 256 → 128 → 10 | 最后一层直接给出 logits |

### 看一眼卷积后的数字

下面显示下标 18 的原图，以及训练好的 CNN 第一层第 0 个通道的响应。每张小图各自缩放色阶，请比较轮廓和位置。

![一张 3 从 28×28 输入到 13×13 池化的中间结果](features-18.png)

卷积核在每个位置对小窗口做加权求和并加上偏置。ReLU 把负数截成 0。池化留下每个 2×2 窗口中的最大值。以本图池化后第 5 行、第 6 列为例（从 0 开始），对应的四个值是 1.6520、0.5248、2.1678 和 1.3486，所以这一格是 **2.1678**。在 Notebook 第 4 节可以换通道、换坐标验证。单个通道的响应不足以断定模型为什么选 8。

**参数有多少？** MLP 第一层有 784 × 100 个权重和 100 个偏置，第二层有 100 × 10 个权重和 10 个偏置，合计 79,510。CNN 第一层卷积共享权重，只有 10 × (3 × 3 + 1) = 100 个参数。整个 CNN 仍有 164,362 个参数，其中仅 `fc1` 就占 500 × 256 + 256 = 128,256 个。

**自己试**　如果输入是 32×32，两次卷积和池化后会得到 20×6×6。此时 `fc1` 仍期待 500 个输入，会出现矩阵形状错误。这就是在输入端统一图片尺寸的原因。

## 3. 用一个 batch 理解反向传播

```bash
python MNIST/代码默写.py
```

这条命令只执行一次参数更新，不会保存模型。下面五行摘自 [练习脚本](../MNIST/代码默写.py)，依赖脚本中已创建的模型和数据。先解释每一步，再尝试默写。

```python
optimizer.zero_grad()                            # 清除上轮累积的梯度
logits = model(x)                                # 前向传播
# 标签是每张图的正确类别编号，损失函数直接接收原始分数。
loss = nn.functional.cross_entropy(logits, labels)
loss.backward()                                  # 计算梯度
optimizer.step()                                 # 根据梯度更新参数
```

交叉熵衡量正确类别得到的概率有多小。模型若给十个类别相同分数，单样本损失是 `-ln(0.1) ≈ 2.303`。PyTorch 的交叉熵直接接收 logits，不要先加 softmax。只有展示预测分数时才需要转为概率。分数高也可能预测错，特别是背景复杂的照片。

用下标 18 的 CNN 预测代入公式，标签为 3，所以取 `P(3) ≈ 0.2797`，得到 `−ln(0.2797) ≈ 1.274`。如果错拿第一名 8 的分数，得到的损失会小很多，衡量的对象也就错了。

**检查点**　把 `optimizer.step()` 临时注释掉再运行。即使已经执行 `backward()`，脚本输出的最大权重变化也应为 0。恢复这一行后再次观察。练习不会改动磁盘权重。

### 自己写一个能学会分类的 MLP

把下面**整段**保存为根目录的 `practice.py`，在终端执行 `python practice.py`。为了看清模型和循环，这次只借用项目的数据读取与划分函数，模型由你搭建。训练使用 2,048 张图，验证使用另外 512 张，不写入任何权重文件。

```python
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from MNIST.digits.data import mnist, split_train
from MNIST.digits.models import ROOT

torch.manual_seed(42)
train, val = split_train(mnist(ROOT / "data", train=True), seed=42)
# 使用不相交的训练和验证子集，只有训练批次会被打乱。
loader = DataLoader(Subset(train, range(2048)), batch_size=64, shuffle=True)
check = DataLoader(Subset(val, range(512)), batch_size=64)

# Sequential 按声明顺序传递张量，最后保留十个未经归一化的类别分数。
model = nn.Sequential(
    nn.Flatten(start_dim=1),
    nn.Linear(784, 100),
    nn.ReLU(),
    nn.Linear(100, 10),
)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

for epoch in range(3):
    model.train()
    for images, labels in loader:
        # MLP 训练和验证都把字节像素缩放到 0～1，保持输入约定一致。
        x = images.float() / 255
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(model(x), labels)
        loss.backward()
        optimizer.step()

    # 每轮都重新统计同一组验证图。此阶段只计算成绩，不更新权重。
    model.eval()
    correct = 0
    with torch.inference_mode():
        for images, labels in check:
            logits = model(images.float() / 255)
            # 沿十个类别选最高分的下标，逐张比较后累加本批答对数。
            correct += (logits.argmax(dim=1) == labels).sum().item()
    print(f"第 {epoch + 1} 轮，答对 {correct} / {len(check.dataset)}")
```

一次 CPU 运行中，第 1、2、3 轮分别答对 **375、421、427** 张。不同环境可能有小幅差异。检查每次统计的分母都是 512，且 `correct` 在每轮验证开始前清零。

- **一轮更新几次？** 一个 batch 是一次送入的数据，epoch 表示完整看过一次训练子集。2,048 ÷ 64 = 32，每轮执行 32 次 `step()`，三轮共 96 次。
- **为什么是 `argmax(dim=1)`？** 每行对应一张图，沿第 1 维选择十个类别中的最大值位置。沿第 0 维会得到每个类别分数最高的样本下标。
- **为什么训练循环里要清零？** PyTorch 会累加梯度。这里希望每次只用当前批次的梯度更新，因此计算前先调用 `zero_grad()`。

### 记住训练图片有多容易？

[Notebook 第 7 节](../MNIST实验课.ipynb) 故意反复用同一批 32 张训练图更新参数，另外取 256 张图做对照。这是一个单独的实验，和上面的 2,048 张图训练不同。

![80 次更新后，32 张训练图全部正确，另 256 张只有 64.45% 正确](overfit.png)

绿色曲线到第 40 步已达到 100%，橙色曲线到第 80 步只有 64.45%。此时还能从绿色曲线上判断哪一步对新图片更好吗？这就是下一节要额外划出验证集的原因。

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

这条命令未传 `--weights`，因此重新评估仓库内置 CNN，方便对照下图。若想继续上一节自己的实验，请传 `--weights runs/lesson/best.pth` 并更换输出目录。

![真实标签按行排列，预测类别按列排列，右侧列出前 12 张错例](cnn-evaluation.png)

打开 `runs/inspect/evaluation.png`。对角线是预测正确的数量。真实为 4、预测为 9 的格子是 7，反过来真实为 9、预测为 4 的格子是 5。右边只展示前 12 张错例，完整统计在左边。

```python
import json
from pathlib import Path

metrics = json.loads(Path("runs/inspect/metrics.json").read_text(encoding="utf-8"))
# 每一行固定真实类别，列表示模型给出的答案。
matrix = metrics["confusion_matrix"]
for digit, row in enumerate(matrix):
    # 某一类没有样本时，召回率的分母为零，跳过该行。
    if sum(row):
        print(digit, f"召回率 {row[digit] / sum(row):.2%}")
```

**自己试**　找出召回率最低的类别。看错例时，把“笔迹本身难以区分”和“裁剪、光照导致细节丢失”分开记录，前者可尝试增加不同笔迹，后者先检查输入预览。

### 最容易漏认的是哪个数字？

内置 CNN 对 **7** 的召回率最低。真实为 7 的 1,028 张里，答对 1,010 张，漏掉 18 张，召回率为 **98.25%**。若问题换成“模型说是 7 时，有多少真的为 7”，分母就换成预测为 7 的 1,021 张，精确率为 **98.92%**。一个按行算，一个按列算。

回到下标 18 的图片。它在矩阵中为第 3 行、第 8 列贡献了 1 次计数（从 0 开始）。所有真实为 3 的图片中，有 4 张被判作 8。看到这个案例，不能直接断定模型总是分不清这两类。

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

微调默认从仓库普通 CNN 开始，使用小学习率更新全模型。微调样本少，不自动划分验证集，只写 `last.pth`。先固定训练方案，再比较两次留出集评估。若要反复调参，另外留出验证样本。最后运行以下命令，检查微调后在官方测试集上的准确率和原有的 98.99% 相差多少。

```bash
python -m MNIST evaluate --weights runs/mine/last.pth
```

仓库里已有的采样图片是黑底亮字 PNG。`--samples` 按父目录数字读取标签，`--sample` 读取单张已处理图片，二者都保留原构图。普通照片用 `--image`，会自动判断背景、裁边并按墨迹重心居中。每张只放一个数字，暂不支持连续数字串。

```bash
python -m MNIST evaluate --model cnn --samples MNIST/MNIST_Pro_digits
python -m MNIST evaluate --model pro --samples MNIST/MNIST_Pro_digits
```

两次回放分别识别对 19 张和 61 张。这个差距提出了一个可以验证的问题：微调版学会了新的笔迹，还是记住了有限样本里的边框和背景？用上面的独立采集实验再做判断。

### 把实验写成一段可检查的结论

每次改变一个条件，保留 `config.json` 和 `metrics.json`。记录时可以直接复制下表。

| 记录项 | 微调前 | 微调后 |
| --- | --- | --- |
| 权重文件 | `CNN_MNIST_model.pth` | `runs/mine/last.pth` |
| 留出目录及数量 | `captures/holdout`，共 ___ 张 | 同一份，___ 张 |
| 答对数 / 总数 | ___ / ___ | ___ / ___ |
| 最常混淆的数字对 | ___ → ___ | ___ → ___ |
| 官方测试集准确率 | 98.99% | ___ % |

如果只采集了 3 和 7，就把结论限定在这两类。如果留出集共 20 张，多答对 1 张就会上升 5 个百分点。写下答对数和总数，读者才能判断差距有多大。

### 学完后试着独立完成

1. 从测试集中找一张两个模型都认错的图。提示：试下标 247，分别记录真实标签、第一名和分数。
2. 用 `--model mlp` 从头训练，评估时带上 `--model mlp` 和自己的 `--weights`，核对评估目录中的配置。
3. 找一位同学换一种笔迹写同一组数字。在不改变模型参数的前提下，观察最常混淆的数字对是否变化。

[返回项目首页](../README.md) · [运行与维护手册](maintenance.md) · [实验课 Notebook](../MNIST实验课.ipynb)
