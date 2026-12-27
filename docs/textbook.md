# 用 PyTorch 学手写数字识别

**MNIST-CNN 项目教材 · 从像素、梯度到独立实验**

[下载 PDF](textbook.pdf) · [项目首页](../README.md) · [配套 Notebook](../MNIST实验课.ipynb) · [命令与排错](maintenance.md)

如果你会写 Python 的循环和函数，但看见 `loss.backward()` 仍说不清发生了什么，这本书从这里开始。你会亲手算出一个神经元的输出、一次分类的损失和一步参数更新，再用同样的思路解释真实模型的错误。

**使用方法**　各章的完整 Python 代码块可以分别保存到仓库根目录的 `practice.py` 后执行。第 10 章的配置检查需要先执行紧挨着它的训练与评估命令。命令行示例在终端执行。每章末尾有一道自测，参考解答在附录。

| 章节 | 核心问题 |
| --- | --- |
| [01　读懂分类任务](#ch01) | 为什么两个模型会给同一张图不同的答案？ |
| [02　像素与批次](#ch02) | 数据从磁盘到模型经历了哪些变化？ |
| [03　线性层与 MLP](#ch03) | 矩阵乘法如何组合像素？ |
| [04　交叉熵与梯度](#ch04) | 模型从一次错误里得到什么信号？ |
| [05　写出训练循环](#ch05) | 学习率、动量和梯度分别做什么？ |
| [06　卷积与池化](#ch06) | 怎样用一个小窗口找到笔画？ |
| [07　搭建完整 CNN](#ch07) | 特征尺寸、参数量和训练模式怎样核对？ |
| [08　控制变量实验](#ch08) | 如何比较三个学习率？ |
| [09　模型选择与评估](#ch09) | 如何查出最常漏认的数字？ |
| [10　保存和复现](#ch10) | 如何证明加载的就是刚训练的模型？ |
| [11　从图片到摄像头](#ch11) | 为什么纸面数字更难识别？ |
| [12　独立项目](#ch12) | 怎样验证微调能否适应新的笔迹？ |
| [附录 A　自测详解](#answers) | 对照推导，定位错误 |
| [附录 B　实验工具](#tools) | 查阅术语、项目文件和资料 |

<a id="ch01"></a>
## 第 1 章　读懂分类任务

### 1.1　从一张图提出可检验的问题

把一张图片交给模型之前，先约定它究竟要回答什么。MNIST 中的每张图只对应一个数字，模型只能从 0 到 9 中选一类。若给它一张空白纸，它仍然会在十个类别中选出分数最高的一个。识别系统需要另外检查画面是否有笔迹。

#### 从第一次运行开始

建议使用 Python 3.12。下载仓库并解压，进入能同时看见 `README.md` 和 `MNIST/` 的目录。使用 Git 的读者也可以克隆项目。

```bash
git clone https://github.com/RandiMingQiu/MNIST-CNN.git
cd MNIST-CNN
python -m venv .venv
```

已解压的读者只执行最后一行。Windows PowerShell 用 `.\.venv\Scripts\Activate.ps1` 激活，macOS 或 Linux 用 `source .venv/bin/activate`。如果只需要 CPU，先查看 [README](../README.md) 的CPU 版安装说明。

```bash
python -m pip install -r requirements.txt
python -m MNIST predict --index 0
python -m MNIST predict --index 18 --model mlp
python -m MNIST predict --index 18 --model cnn
```

安装依赖需要网络，图片和预训练权重已在仓库中。第一次预测应显示真实标签 7、预测结果 7。接着，两种模型看到了同一张标为 3 的图片。下标从 0 开始，18 代表第 19 个样本。

#### 记录比猜测更可靠

建一个实验记录，写下样本编号、真实标签、模型、预测类别和最高分。保留这些字段，后面就能区分“模型答错了”和“读取的样本不一样”。

> **阅读约定**　文中的小数按显示精度取近似值。没有特别说明时，推理示例使用仓库内置权重，训练示例使用新初始化的模型。先保留原始设置跑一次，再做改动。

### 1.2　模型选了 8，标签却写着 3

![测试图 18 和两个模型给出的十类分数](prediction-18.png)

原图的上半段向左回钩，下半段也接近闭合。MLP 把最高分给了 3。CNN 把 69.55% 给了 8，只给 3 留下 27.97%。这些观察能提出关于笔迹的假设，但单看图还不能确定误判原因。

#### 四个不要混淆的量

| 名称 | 图 18 的 CNN 结果 | 含义 |
| --- | --- | --- |
| 标签 | 3 | 数据集提供的参考答案 |
| 预测 | 8 | 十个原始分数中最大值的位置 |
| 最高类别概率 | 69.55% | 当前模型在这张图上分配给 8 的概率 |
| 测试集准确率 | 98.99% | 固定模型在 10,000 张图中答对的比例 |

MLP 在全部测试图上答对 9,788 张，CNN 答对 9,899 张，差额是 111 张。两种模型可能各自答对一批对方答错的图。仅凭两个总数，无法得出“恰好有 111 张图的预测发生变化”。

模型输出也没有天然的可信度保证。试试把下标换成 247。这次真实标签是 4，两个模型都判成 2，MLP 甚至给 2 分配了约 99.15% 的概率。要检验打分是否可靠，需要收集许多同等分数的预测，查看其中实际答对的比例。

> **自测 01**　假设有 30 张图是 MLP 答对、CNN 答错。根据上面的总数，CNN 答对而 MLP 答错的图有多少张？能否据此确定两个模型一共在哪些图片上给出了不同答案？

<a id="ch02"></a>
## 第 2 章　像素与批次

### 2.1　把灰度图还原成一张数字表

一张 MNIST 图片由 28 行、28 列组成。每个像素用一个无符号 8 位整数保存，可表示 0 到 255。0 最暗，255 最亮。左图框出了原图的一小块，右图把这块区域中的像素逐个写了出来。

![下标 18 的图片及第 6 至 11 行、第 11 至 16 列像素](pixel-window.png)

```python
from MNIST.digits.data import mnist
from MNIST.digits.models import ROOT

# train=False 选官方测试集，确保下标 18 对应本章的手写 3。
test = mnist(ROOT / "data", train=False)
image, label = test[18]
print(image.shape, image.dtype, label.item())
# 前一个范围选行，后一个选列。切片右端不包含在结果内。
print(image[6:12, 11:17])
print(image[7, 14].item())
```

切片包含起点、排除终点。这里取出 6 行 6 列。第 7 行、第 14 列位于这块区域的第 2 行、第 4 列，值为 128。先写行号再写列号，和常见平面坐标的横纵顺序不同。

#### 为什么要变成浮点数

神经网络要保留小数与负数。MLP 将 128 除以 255，得到约 0.502。CNN 在相同缩放后再计算 `(0.502 − 0.1307) / 0.3081 ≈ 1.205`。减均值使刻度以训练集均值为中心，除以标准差使量纲便于比较。

0.1307 和 0.3081 对应训练集缩放后的统计量。若每张图都重新计算自己的均值和标准差，输入规则就变了。项目在 [data.py](../MNIST/digits/data.py) 统一执行转换。传入已经除过 255 的值，会让前景和背景的差异再缩小 255 倍。

### 2.2　从一张图到一次参数更新

训练时，`Dataset` 规定如何按下标取样本，`DataLoader` 把多个样本组成一个批次。批次越大，单次更新用到的样本一般越多，同时消耗更多内存。

```python
from torch.utils.data import DataLoader
from MNIST.digits.data import mnist, inputs, split_train
from MNIST.digits.models import ROOT

data = mnist(ROOT / "data", train=True)
# 验证图只从训练集抽取，官方测试图留到最后。
train, val = split_train(data, seed=42)
loader = DataLoader(train, batch_size=64, shuffle=True)
# 取出第一批，检查灰度通道加入前后的维度。
images, labels = next(iter(loader))
print(len(train), len(val), len(loader))
print(images.shape, labels.shape)
print(inputs(images, "cnn").shape)
# 比较原始下标，确保没有样本同时进入两组。
assert set(train.indices).isdisjoint(val.indices)
```

输出的数量依次为 54,000、6,000、844。前两个是样本数，第三个是每轮的批次数。训练集按固定随机种子划分，验证集用于比较方案。官方另有 10,000 张测试图，留到方案确定后做最终检查。

| 阶段 | 形状 | 读法 |
| --- | --- | --- |
| 原始图像批次 | [64, 28, 28] | 64 张二维灰度图 |
| 卷积输入 | [64, 1, 28, 28] | 每张图有 1 个通道 |
| 标签 | [64] | 每张图一个类别编号 |
| 输出 | [64, 10] | 每张图十个类别分数 |

`images[0]` 只剩下高和宽。`images[:1]` 保留长度为 1 的批次维度。单图预测时，项目先用 `unsqueeze(0)` 增加批次维，再用 `inputs` 增加通道维。

> **自测 02**　54,000 张训练图按每批 64 张分组，最后一批有几张？如果在网络中直接写 `x.view(64, -1)`，为什么可能直到最后一批才报错或产生错误形状？

<a id="ch03"></a>
## 第 3 章　线性层与多层感知机

### 3.1　手算一个神经元

先把问题缩小。假设一张图只有两个像素，缩放后为 `x = [0.2, 0.8]`。一个神经元给两个像素的权重分别是 0.5 和 −0.25，偏置为 0.3。

**加权求和**　`z = 0.5 × 0.2 − 0.25 × 0.8 + 0.3 = 0.2`。第一个像素变亮会提高输出，第二个变亮会压低输出。偏置即使在两个像素都为零时也能改变输出。

**激活**　ReLU 定义为 `max(0, z)`。当 z 为 0.2 时输出 0.2。把偏置改成 −0.3，z 变成 −0.4，激活后输出 0。

```python
import torch
from torch import nn

layer = nn.Linear(2, 1)
# 先写入手算用的权重。no_grad 避免记录这次人为赋值。
with torch.no_grad():
    layer.weight.copy_(torch.tensor([[0.5, -0.25]]))
    layer.bias.fill_(0.3)
# 每行是一个样本，两行共用同一个神经元的权重和偏置。
x = torch.tensor([[0.2, 0.8], [0.0, 1.0]])
print(layer(x).detach().flatten().tolist())
```

第二张图的输出约为 0.05。注意两张图使用同一组参数。`no_grad` 只用在手动设定参数时，避免把初始化过程记录进求导图。

#### 为什么要插入非线性

如果连续做两次变换 `h = W₁x + b₁`、`z = W₂h + b₂`，代入可得 `z = (W₂W₁)x + W₂b₁ + b₂`。把括号里的乘积和末尾两项分别记为新权重与新偏置，就又得到一个线性层的形式。增加 ReLU 后，输入穿过零点时，某个神经元可以从无响应切换到有响应，整张网络就能表达更复杂的分界。

### 3.2　把 784 个像素接到十个类别

[models.py](../MNIST/digits/models.py) 中的 MLP 有两个可学习的层。先将每张图片按固定顺序排成一行，再提取 100 个隐藏特征，最后为十个数字各给出一个分数。展平保留全部像素值，但网络结构不再显式规定哪些像素是邻居。

```python
import torch
from MNIST.digits.models import MLP

model = MLP()
x = torch.zeros(3, 1, 28, 28)
# 只合并通道、高、宽三个维度，保留 3 个样本。
flat = x.flatten(1)
hidden = torch.relu(model.fc1(flat))
scores = model.fc2(hidden)
print(flat.shape, hidden.shape, scores.shape)
# 检验拆开的逐层计算与直接调用网络得到的分数是否相同。
torch.testing.assert_close(scores, model(x))
for name, param in model.named_parameters():
    print(name, tuple(param.shape), param.numel())
```

输出形状从 `[3, 784]` 到 `[3, 100]`，再到 `[3, 10]`。在 PyTorch 里，`Linear(in, out)` 的权重保存为 `[out, in]`。以每行一个样本的矩阵 X 为输入，实际计算相当于 `X @ W.T + b`，同一个偏置向量会加到每一行。

| 参数 | 形状 | 元素数 |
| --- | --- | ---: |
| fc1.weight | 100 × 784 | 78,400 |
| fc1.bias | 100 | 100 |
| fc2.weight | 10 × 100 | 1,000 |
| fc2.bias | 10 | 10 |
| 合计 | | 79,510 |

这段代码只检查计算是否一致。全零输入加上随机初始化的权重，不足以判断网络学得好不好。想得到项目历史成绩，还要加载对应权重并使用完整测试集。

> **自测 03**　把隐藏层宽度从 100 改成 200，保持输入和输出不变。两个线性层分别有多少个可学习参数？把 batch 从 3 改成 64 会再增加多少参数？


<a id="ch04"></a>
## 第 4 章　从分数到梯度

### 4.1　用三个类别算一次交叉熵

模型最后一层输出的原始分数叫 logits。它们可以为负，也不要求总和为 1。若只需要类别编号，直接找最大值的位置即可。若要比较各类别分配到的概率，就用 softmax。

为了手算，先取三个类别。设它们的分数为 `[ln 2, ln 3, ln 5]`，其中 ln 表示自然对数。softmax 先对每个分数取指数，再除以所有指数之和。

| 类别 | 分数 | 取指数 | 除以总和 10 |
| --- | ---: | ---: | ---: |
| 0 | ln 2 | 2 | 0.2 |
| 1 | ln 3 | 3 | 0.3 |
| 2 | ln 5 | 5 | 0.5 |

假设标签是 1。单样本交叉熵为 **真实类别概率的负自然对数**，即 `L = −ln(0.3) ≈ 1.204`。模型虽选了 2，损失仍然取标签 1 对应的概率。若它把标签 1 的概率提高到 0.9，损失降为约 0.105。

```python
import torch
from torch.nn.functional import cross_entropy

# 先取对数，使 softmax 的分子恰好与 2、3、5 成比例。
z = torch.tensor([[2., 3., 5.]]).log()
y = torch.tensor([1])
p = z.softmax(dim=1)
print(p, cross_entropy(z, y).item())
# 标签 1 对应第 2 列。取负对数后与库函数的结果核对。
torch.testing.assert_close(-p[0, 1].log(), cross_entropy(z, y))
# 分数同时平移不改变概率，允许浮点运算引入微小误差。
torch.testing.assert_close((z + 1000).softmax(1), p,
                           atol=0.0001, rtol=0)
```

所有分数加同一常数，分子和分母都乘上同一个因子，结果不变。实现时可以先减去最大分数，避免指数过大。训练代码直接把 logits 送入 `cross_entropy`，由库完成稳定的对数运算。若先手动调用 softmax，损失函数会把概率误当成新分数。

### 4.2　反向传播到底传回了什么

梯度描述参数稍微增加时损失的变化趋势。先问一个更小的问题，若调整某一个输出分数，损失如何变化？

#### 从损失推到输出层

用 `zᵢ` 表示类别 i 的分数，`S` 表示所有 `exp(zᵢ)` 的和，标签为 y。把上一节的定义展开，可得：

1. `L = −ln(exp(zᵧ) / S) = ln S − zᵧ`。
2. 对第 k 个分数求导。`ln S` 的导数为 `exp(zₖ) / S`，也就是第 k 类的概率。
3. 最后一项 `−zᵧ` 只有在 k 等于 y 时贡献 −1。因此正确类别的梯度为 `pₖ − 1`，其他类别为 `pₖ`。

上例的梯度是 `[0.2, −0.7, 0.5]`。沿负梯度方向直接调分数时，第二项上升，其他两项下降。真实训练会继续把这些梯度传回产生分数的权重。

```python
import torch
from torch.nn.functional import cross_entropy

# 对数运算后才开启梯度跟踪，直接观察分数 z 上的梯度。
z = torch.tensor([[2., 3., 5.]]).log().requires_grad_()
loss = cross_entropy(z, torch.tensor([1]))
loss.backward()
print(z.grad)
# 从三个概率中只扣去真实标签位置的 1，检验手算结果。
torch.testing.assert_close(z.grad, torch.tensor([[.2, -.7, .5]]))
```

#### 沿着一个权重继续往回走

假设类别 1 的分数由 `z₁ = w × h + b` 得到，输入特征 h 为 0.8。分数对 w 的导数是 0.8。按链式法则，损失对 w 的导数为 `−0.7 × 0.8 = −0.56`。批量使用默认平均损失时，还要对所有样本的贡献取平均。

> **自测 04**　保持三个分数不变，把标签改成 2。算出交叉熵、三个分数的梯度以及它们的和。为什么梯度的和应为 0？

<a id="ch05"></a>
## 第 5 章　让参数开始学习

### 5.1　从一步更新理解学习率和动量

上一章得到某个权重的梯度 −0.56。若目前权重为 0.5，学习率为 0.1，一步普通随机梯度下降（SGD）后，`w = 0.5 − 0.1 × (−0.56) = 0.556`。梯度指出局部变化趋势，学习率决定沿这个方向走多远。

#### 第二步为什么还记得第一步

本项目使用动量 0.9，默认不加权重衰减，也没有启用 Nesterov 加速。在这些条件下，每一步先保留上一缓冲量的 90%，再叠加当前梯度。第一步缓冲量直接取当前梯度。

| 步骤 | 当前梯度 | 动量缓冲量 | 更新后权重 |
| --- | ---: | ---: | ---: |
| 初始 | — | 0 | 0.5000 |
| 1 | −0.56 | −0.56 | 0.5560 |
| 2 | +0.10 | 0.9 × (−0.56) + 0.10 = −0.404 | 0.5964 |

第二步的梯度已经转正，累计动量仍为负，因此权重继续上升。持续同向的梯度能加快移动，方向突然改变时也可能出现越过最低点的情况。

```python
import torch

w = torch.nn.Parameter(torch.tensor(0.5))
# 两步共用同一个优化器，否则第二步会丢失第一步的动量。
opt = torch.optim.SGD([w], lr=0.1, momentum=0.9)
for g in [-0.56, 0.10]:
    opt.zero_grad()
    # 只在此演示中手动填入梯度，代替损失的反向传播。
    w.grad = torch.tensor(g)
    opt.step()
    print(round(w.item(), 4))
```

这里手动指定梯度，只为分开观察优化器的行为。正常训练由 `loss.backward()` 计算梯度。`zero_grad()` 清空参数上的本次梯度，不会清掉优化器里的历史动量。

### 5.2　写出一轮最小训练程序

把下面的完整代码保存为仓库根目录的 `practice.py`。它只用 256 张训练图，在 CPU 上完成 4 次更新。程序不写入磁盘权重。

```python
import torch
from torch.utils.data import DataLoader, Subset
from MNIST.digits.data import mnist, inputs, split_train
from MNIST.digits.models import ROOT, MLP

torch.manual_seed(42)
train, _ = split_train(mnist(ROOT / "data", True), 42)
# 截取 256 张训练图，因此这一轮会更新四次。
loader = DataLoader(Subset(train, range(256)), batch_size=64)
model = MLP()
opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
model.train()
total, count = 0.0, 0
for images, labels in loader:
    # 每批清空旧梯度，计算损失后先求导再更新。
    opt.zero_grad(set_to_none=True)
    logits = model(inputs(images, "mlp"))
    loss = torch.nn.functional.cross_entropy(logits, labels)
    loss.backward()
    opt.step()
    # 乘以批大小，把批均值还原为本批损失之和。
    total += loss.item() * len(labels)
    count += len(labels)
print(count, round(total / count, 4))
```

项目环境中的一次输出为 `256 2.3086`。只有四次更新，损失接近十类均匀猜测时的 2.303 并不奇怪。

#### 逐行调试时看什么

在 `backward()` 前检查 `model.fc2.weight.grad`，因为刚刚清空，它应为 `None`。在反向传播后，它变成和权重同形的张量。要比较更新前后，需在 `step()` 之前保存 `model.fc2.weight.detach().clone()`。只用 `detach()` 会共享底层存储，参数变化也会出现在“旧值”里。

损失默认是批内平均数，乘以当前批大小再累计可以正确处理最后一个小批次。[engine.py](../MNIST/digits/engine.py) 将累计值留在计算设备上，整轮结束才读取标量，减少 GPU 等待。

> **自测 05**　第一批有 64 张，平均损失 0.2。第二批只有 16 张，平均损失 1.0。求所有样本的平均损失。若把两批等权平均，会高估还是低估？

<a id="ch06"></a>
## 第 6 章　看见卷积和池化

### 6.1　滑动窗口如何发现局部变化

想象一条从左暗到右亮的边界。若小窗口覆盖这条边界，右列像素之和会大于左列。一个 3×3 卷积核就可以实现这个比较。先使用人选的权重，理解运算，再让网络自己学习权重。

```text
输入窗口 X             核 K
0  1  2               -1  0  1
0  1  3               -1  0  1
1  2  4               -1  0  1
```

逐项相乘再求和，得到 `(2 + 3 + 4) − (0 + 0 + 1) = 8`。左右翻转输入，响应变为 −8。若图像完全均匀，左右列和相同，响应为 0。这里假设偏置为 0。

```python
import torch
from torch.nn.functional import conv2d

x = torch.tensor([[0., 1., 2.], [0., 1., 3.], [1., 2., 4.]])
k = torch.tensor([[-1., 0., 1.]] * 3)
# 左右翻转应改变符号，均匀区域应得到零响应。
for patch in [x, x.flip(1), torch.ones_like(x)]:
    # 二维窗口和核各补两个维度，适配 conv2d 的四维约定。
    y = conv2d(patch[None, None], k[None, None])
    print(y.item())
```

`[None, None]` 在二维矩阵前增加两个维度。输入依次对应批次、输入通道、高、宽。核依次对应输出通道、输入通道、核高、核宽。PyTorch 的卷积层按互相关约定运算，计算前不翻转卷积核。

#### 位置改变时，为什么不需要新参数

同一组权重从左到右、从上到下滑动。一个核可以在不同位置寻找相似的局部模式。训练时，各位置的误差信号共同更新这一个核。这个性质叫参数共享。它让网络能复用局部特征，但不能保证把数字移到任何位置，分类结果都相同。

### 6.2　尺寸怎么算，信息丢在哪里

![数字 3 经过卷积、ReLU 和最大池化后的结果](features-18.png)

上图取自训练好的 CNN 第一层的第 0 个通道。四幅图各自缩放了颜色范围。亮色表示该图内响应较高的位置，不能用不同图的颜色直接比较绝对数值。

#### 卷积输出的边长

当膨胀率为 1，输入边长为 n，两侧各补 p 个像素，窗口宽度为 k，移动步长为 s，输出边长为 `floor((n + 2p − k) / s) + 1`。floor 表示向下取整。最后的加 1 来自第一个合法窗口。

本项目中，第一层卷积从 28 得到 26。最大池化窗口为 2×2，步长为 2，从 26 得到 13。第二层卷积得到 11，下一次池化得到 5。11 不能被 2 整除，最后一个不完整的窗口被舍去。

#### 最大池化的反向传播

考虑一个真实池化窗口，四个响应依次为 1.6520、0.5248、2.1678、1.3486。输出约为 2.1678。若来自下一层的梯度为 0.4，最大值唯一且窗口互不重叠，只有第三项获得 0.4，其余三项在这条路径得到 0。

池化缩小空间尺寸，也丢掉了小区域内其余像素的强弱和精确位置。细小的开口有时能帮助区分 3 和 8。要判断池化有没有影响这种细节，需要实际比较不同网络，不能由这一幅特征图断言。

> **自测 06**　把输入改成 32×32，其他设置不变。两次卷积和两次池化后，依次写出四个边长。为什么模型的第一个全连接层会报尺寸错误？


<a id="ch07"></a>
## 第 7 章　搭建完整 CNN

### 7.1　逐层检查尺寸与参数量

读网络时，建议分别画两列。左列记数据的形状，右列记这层存了多少参数。前者可能随 batch 大小变化，后者由网络定义决定。

| 操作 | 单张图片对应的输出 | 可学习参数 |
| --- | --- | ---: |
| 输入 | 1 × 28 × 28 | 0 |
| conv1，3×3 | 10 × 26 × 26 | 100 |
| ReLU 与池化 | 10 × 13 × 13 | 0 |
| conv2，3×3 | 20 × 11 × 11 | 1,820 |
| ReLU 与池化 | 20 × 5 × 5 | 0 |
| 展平 | 500 | 0 |
| fc1，ReLU，Dropout | 256 | 128,256 |
| fc2，ReLU，Dropout | 128 | 32,896 |
| fc3 | 10 | 1,290 |

第二层卷积接收 10 个通道。它的每个输出通道需要 `10 × 3 × 3` 个权重和一个偏置，20 个输出通道合计 1,820。第一个全连接层有 `500 × 256 + 256` 个参数，约占全网络 78%。如果想减小权重文件，值得先研究这里。

```python
import torch
from MNIST.digits.models import CNN

net = CNN().eval()
x = torch.zeros(2, 1, 28, 28)
with torch.inference_mode():
    # 每组先卷积再截去负值，最后通过池化缩小空间尺寸。
    h = net.pool(net.conv1(x).relu())
    h = net.pool(net.conv2(h).relu())
    # 提前核对特征数，避免长训练开始后才发现尺寸不匹配。
    assert h.flatten(1).shape[1] == net.fc1.in_features
    print(h.shape, net(x).shape)
print(sum(p.numel() for p in net.parameters()))
```

输出应包含 `[2, 20, 5, 5]`、`[2, 10]` 和 164,362。若改变卷积核或池化方式，先运行这个形状检查，再启动长训练。

### 7.2　同一张图为何两次输出不同

本项目的 CNN 在两个隐藏全连接层后使用 Dropout，丢弃概率为 0.4。训练时，每次前向传播随机将部分激活置零，保留下来的值乘以 `1 / 0.6`，使其期望值保持不变。评估时这一步直接传递输入。

例如某个激活原本为 3。训练时它以 0.4 的概率变成 0，以 0.6 的概率变成 5，期望是 `0.4 × 0 + 0.6 × 5 = 3`。单次结果仍然有波动。

```python
import torch
from MNIST.digits.models import WEIGHTS, build_model
from MNIST.digits.data import inputs, mnist
from MNIST.digits.models import ROOT

torch.manual_seed(42)
net = build_model("cnn", WEIGHTS["cnn"])
img, _ = mnist(ROOT / "data", False)[18]
# 加一维表示批大小为 1，再由 inputs 插入灰度通道。
x = inputs(img.unsqueeze(0), "cnn")
with torch.inference_mode():
    # 关闭梯度记录后仍能切换 Dropout，观察同一输入的两次输出。
    net.train()
    print("训练模式", (net(x) - net(x)).abs().max().item())
    net.eval()
    print("评估模式", (net(x) - net(x)).abs().max().item())
```

#### 两个独立的开关

- `model.train()` 和 `model.eval()` 控制依赖工作模式的层。评估模式下仍可计算梯度。
- `torch.inference_mode()` 关闭推理区域中的自动微分记录等开销，不负责切换 Dropout。因此上例在推理上下文中仍能观察到训练模式的随机性。

重复预测时，先确认输入像素、参数文件和模型模式都相同。即使类别没有变化，两次的原始分数也可能不同，比较完整分数更有辨别力。

> **自测 07**　如果在每次验证后忘记切回训练模式，后续训练还有梯度吗？对这个 CNN 的 Dropout 会有什么影响？先在 [engine.py](../MNIST/digits/engine.py) 找到避免这一问题的代码。

<a id="ch08"></a>
## 第 8 章　做一次控制变量实验

### 8.1　学习率改变，其他条件如何保持一致

**研究问题**　在固定数据和五轮训练预算下，哪一档学习率能让本项目的 MLP 获得更高的第 5 轮验证准确率？先写好比较规则，再查看结果。

固定划分后，取 4,096 张训练图和 1,024 张验证图。每档学习率用 3 个种子分别训练。相同种子下，各档使用相同初始权重，且用独立生成器安排相同的打乱顺序。每次训练都重新创建优化器，避免上一轮实验留下的动量影响下一组。

```python
import torch
from torch.utils.data import DataLoader, Subset
from MNIST.digits.data import mnist, split_train
from MNIST.digits.engine import train_epoch, evaluate
from MNIST.digits.models import ROOT, MLP

torch.set_num_threads(2)
# 将数据划分放在循环外，九次实验都看同一批样本。
train, val = split_train(mnist(ROOT / "data", True), 42)
small = Subset(train, range(4096))
check = DataLoader(Subset(val, range(1024)), batch_size=64)

for seed in [7, 17, 27]:
    for lr in [0.001, 0.01, 0.1]:
        # 在构造模型之前重置种子，让同一种子的三组起点一致。
        torch.manual_seed(seed)
        model = MLP()
        # 单独控制打乱顺序，避免模型初始化影响抽样。
        rng = torch.Generator().manual_seed(seed)
        batches = DataLoader(small, batch_size=64,
                             shuffle=True, generator=rng)
        # 每个方案都从空的动量状态开始。
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
        for epoch in range(1, 6):
            train_epoch(model, batches, opt, "mlp", "cpu")
            result = evaluate(model, check, "mlp", "cpu")
            print(seed, lr, epoch, result.summary()["correct"],
                  round(result.loss, 5))
```

每行输出依次为随机种子、学习率、轮次、验证答对数和平均验证损失。应得到 45 行。用答对数除以 1,024 可以恢复准确率。训练数据只来自官方训练集，此处不需要读取测试集。

### 8.2　平均值、波动与结论边界

![三种学习率在五轮训练中的平均验证准确率，阴影表示三次实验的最小值到最大值](lr-study.png)

实线为三个种子的平均验证准确率，阴影是各轮的最小值至最大值。下表是第 5 轮结果，完整的 [45 条实验记录](lr-study.csv) 可下载后逐项核对。实验环境为 Python 3.12、PyTorch 2.8.0 CPU 版，使用两个计算线程。

| 学习率 | 种子 7 | 种子 17 | 种子 27 | 平均准确率 |
| ---: | ---: | ---: | ---: | ---: |
| 0.001 | 763 | 760 | 747 | 73.89% |
| 0.01 | 917 | 913 | 923 | 89.62% |
| 0.1 | 943 | 952 | 951 | 92.64% |

各次实验分母都是 1,024。学习率 0.1 在这三个种子下都优于 0.01。以种子 17 为例，它在第 2、3、4 轮分别答对 940、919、941 张，出现过回落。仅报告最好的一轮会隐藏这种变化。

#### 可以得出多强的结论

可以报告在这里的样本、模型、优化器和预算下，0.1 的第 5 轮平均验证准确率最高。不能由此断言它适合所有 CNN。三个种子共用一个验证子集，阴影展示的是随机初始化与批次顺序带来的观察范围，不能当成总体置信区间。

> **自测 08**　如果想研究训练轮数增加后 0.001 能否追上 0.01，应如何修改实验？为什么不宜只给 0.001 额外的训练机会，再宣称它在相同预算下表现更好？

<a id="ch09"></a>
## 第 9 章　选择权重与读懂错误

### 9.1　最后一轮不一定最适合部署

现在回到完整的 CNN。在项目根目录依次运行两条命令。若目录已经存在，给新实验换个名字，并同步修改第二行路径。

```bash
python -m MNIST train --epochs 5 --seed 42 --device cpu --out runs/book
python -m MNIST evaluate --weights runs/book/best.pth --device cpu
```

![训练和验证损失曲线](training-loss.png)

项目用验证集平均交叉熵最低的轮次保存 `best.pth`，另把最近一轮保存为 `last.pth`。下面是本项目一次实测的最后三轮。

| 轮次 | 训练损失 | 验证损失 | 验证准确率 |
| ---: | ---: | ---: | ---: |
| 3 | 0.08394 | 0.06842 | 98.22% |
| 4 | 0.06856 | 0.05142 | 98.65% |
| 5 | 0.05610 | 0.05156 | 98.60% |

第 4 轮按事先约定的规则胜出。第 5 轮的验证损失只高约 0.00014，一次微小回升不足以证明训练已经严重过拟合。比较更多轮次或重复实验，才能判断趋势是否持续。

这次第 4 轮权重在官方测试集上答对 9,870 张。项目随附的普通 CNN 答对 9,899 张。两份权重来自不同训练过程，核对成绩时要同时记下加载路径。

### 9.2　从混淆矩阵定位最常漏认的数字

运行 `python -m MNIST evaluate --out runs/book-report`。这次刻意省略 `--weights`，以便用内置普通 CNN 复现下表。左图行是真实标签，列是模型预测。空白格表示计数为零。

![内置 CNN 的混淆矩阵及前十二张错例](cnn-evaluation.png)

#### 以数字 7 为例

- 真实为 7 的行合计 1,028 张，主对角线为 1,010。召回率为 `1010 / 1028 ≈ 98.25%`。它回答有多少真实的 7 被找到了。
- 预测为 7 的列合计 1,021 张。精确率为 `1010 / 1021 ≈ 98.92%`。它回答模型说是 7 时有多可靠。
- F1 是两者的调和平均，这里可直接算成 `2 × 1010 / (1028 + 1021) ≈ 98.58%`。

数字 7 的召回率在十类中最低。看右侧错例时要记住，图中只展示按数据顺序遇到的前 12 张。它们不能代表全部 101 张错例的类别占比。完整计数保存在 `runs/book-report/metrics.json`。

> **自测 09**　真实为 4 的 982 张中答对 971 张，一共 977 张被预测为 4。算出漏认数、误报数、召回率和精确率。若你的任务最怕漏掉数字 4，应该优先观察哪一项？

<a id="ch10"></a>
## 第 10 章　保存、加载与复现

### 10.1　证明磁盘上的模型还能给出同一组分数

一个 `state_dict` 是从参数名和持久缓冲区名到张量的映射。权重文件并没有完整描述输入怎样预处理，也没有保存 Python 的 `forward` 实现。恢复模型需要匹配的网络结构以及相同的预处理规则。

下面进行一次保存后重新加载的检查。临时目录会在代码结束时自动清理，不会覆盖仓库里的任何权重。

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from MNIST.digits.data import inputs, mnist
from MNIST.digits.models import ROOT, WEIGHTS, build_model

before = build_model("cnn", WEIGHTS["cnn"]).eval()
images, _ = mnist(ROOT / "data", False)[:8]
x = inputs(images, "cnn")
# 临时目录退出时自动清理，原权重保持不变。
with TemporaryDirectory() as folder:
    path = Path(folder) / "copy.pth"
    torch.save(before.state_dict(), path)
    # 重新创建网络，保证对比的是从磁盘恢复的参数。
    after = build_model("cnn", path).eval()
    with torch.inference_mode():
        a, b = before(x), after(x)
        # 核对 8 张图的全部 80 个分数，而非只核对第一名。
        torch.testing.assert_close(a, b)
        print(a.shape, (a - b).abs().max().item())
```

在本次 CPU 实验中，两次输出都是 `[8, 10]`，最大绝对差值为 0。只检查第一名会漏掉分数上的变化。即便这一检查通过，也只表明相同输入经过保存与加载后结果一致，不能替代完整评估。

#### 为什么两个 CNN 文件能互换

`cnn` 和 `pro` 使用同一套层名和张量形状，区别在于参数值。MLP 与 CNN 的参数形状不同，不能靠改文件名转换。项目读取可信来源的参数字典时指定 `weights_only=True`，并先映射到 CPU。

### 10.2　如何让另一个人复现实验

复现首先要明确目标。若目标是重新评估同一份权重，就固定模型、文件、预处理和测试样本。若目标是重新训练，还需记录初始化、批次顺序、计算设备和选择规则。

#### 检查点与热启动

项目通过 `--weights` 加载已有参数，之后创建新的 SGD 优化器。这叫热启动。上一轮的动量、训练进度和随机数状态不会自动恢复。如果需要精确接着中断点训练，还需要保存这些状态，以及用到的学习率调度器状态。

```bash
python -m MNIST train --model mlp --epochs 1 --limit 256 --out runs/a
python -m MNIST evaluate --model mlp --weights runs/a/best.pth --limit 100 --out runs/b
```

打开 `runs/b/config.json`，确认其模型和权重路径，然后检查指标是否满足基本约束。这是一次快速检查，100 张的分数不适合写成完整测试成绩。

```python
import json
from pathlib import Path

def read(name):
    text = (Path("runs/b") / name).read_text(encoding="utf-8")
    return json.loads(text)

cfg, result = read("config.json"), read("metrics.json")
matrix = result["confusion_matrix"]
# 先确认模型与权重文件，再核查报告内部的计数关系。
assert cfg["model"] == "mlp"
assert Path(cfg["weights"]) == Path("runs/a/best.pth")
# 矩阵所有格子之和是样本总数，主对角线之和是答对数。
assert sum(map(sum, matrix)) == result["count"] == 100
assert sum(matrix[i][i] for i in range(10)) == result["correct"]
print(result["accuracy"])
```

> **自测 10**　旧权重已经看过全部 60,000 张训练图。你再从里面随机抽 6,000 张作验证集，继续训练后报告验证分数。这一分数存在哪个问题？换一个随机种子能解决吗？


<a id="ch11"></a>
## 第 11 章　从标准图片到真实笔迹

### 11.1　先看模型收到的图片

如果在测试集上能识别 99% 左右的数字，为什么把摄像头对准白纸就可能失败？真实照片里混入了光照、纸张边缘和背景纹理。模型训练时看到的是居中的亮色数字，图像外观变化会改变输入的统计分布。这种差异常称为分布偏移。

#### 三个入口，三种输入约定

| 入口 | 适合输入 | 程序会做什么 |
| --- | --- | --- |
| `--index` | 官方测试图 | 直接取原始像素和标签 |
| `--sample` | 已采集的黑底亮字图 | 转灰度并统一尺寸，保留构图 |
| `--image` | 自己的单个数字照片 | 判断前景、裁边、缩放和居中 |

下面的实验无需真实相机。先取一张标准图，人工构造白纸黑字、偏离中心的输入。再检查处理后的尺寸和最亮、最暗像素。

```python
from PIL import Image, ImageOps
from MNIST.digits.data import mnist, prepare_digit
from MNIST.digits.models import ROOT

image, _ = mnist(ROOT / "data", False)[0]
# 把标准图反色后贴到白底右侧，模拟偏离中心的纸面数字。
paper = Image.new("L", (140, 100), 255)
ink = ImageOps.invert(Image.fromarray(image.numpy()))
paper.paste(ink.resize((56, 56)), (70, 15))
# 模拟普通照片的处理流程，再确认缩放后没有丢失全部笔迹。
out = prepare_digit(paper)
print(out.shape, out.min().item(), out.max().item())
assert out.shape == (28, 28)
assert out.min() == 0 and out.max() > 0
```

[prepare_digit](../MNIST/digits/data.py) 先把透明区域合成到白底上，再用边缘亮度估计背景。它保持比例将笔迹长边缩放到 20 像素，在 28×28 的画布上居中。若文字贴边或纸面阴影很重，背景估计就可能失效。

### 11.2　从一帧到稳定的实时预测

安装交互依赖后，先确认能够看到画面，退出预览再启动识别。按 `q` 或 Esc 退出。外接相机可尝试 `--camera 1`。无摄像头时可运行 `python -m MNIST draw`，按住鼠标左键书写，按 `c` 清空。

```bash
python -m pip install -r requirements-camera.txt
python -m MNIST camera --mode preview
python -m MNIST camera
```

#### 沿着 [live.py](../MNIST/digits/live.py) 追踪一帧

1. 从短边长度的一半确定中心正方形。若画面宽 640、高 480，区域边长为 240，左上角坐标为 (200, 120)。先截取，再画绿色框，以免框线混入输入。
2. 由 BGR 转灰度，用 5×5 高斯模糊降低局部噪点。最大与最小灰度之差不足 35 时跳过这一帧。
3. 用 Otsu 方法按灰度直方图选择阈值，反转白纸黑字。若前景占比不在 0.5% 到 65% 之间，程序不输出数字。阈值是当前项目的经验设置。
4. 将有效图像变为 28×28。根据右上角预览判断笔迹是否完整。若预览只剩一条纸边，先调整构图。
5. 对最近最多五个有效帧的十类概率逐项取平均。遇到空白帧就清空历史，避免旧数字影响下一次书写。

#### 平滑有什么代价

相邻帧高度相关，平均可以降低短时抖动，也会让数字切换变慢。如果先写 1 再立刻写 7，旧帧仍可能占多数。切换时移开纸张，使画面出现一次空白，是一个简单的验证办法。

> **自测 11**　只考虑 3 和 8 两类。连续三帧给 3 的概率为 0.51、0.51、0.01，剩余概率都给 8。按每帧第一名多数投票会选谁？按项目的平均概率会选谁？

<a id="ch12"></a>
## 第 12 章　独立项目与微调验证

### 12.1　先写实验方案，再采集数据

普通 CNN 在仓库 63 张自采图上答对 19 张，微调版本答对 61 张。因为这些图可能参与过历史微调，我们无法直接从中推断对新笔迹的提升。本章用新采集的两组样本重新检验。

#### 有摄像头的方案

把目标限定为“在同一设备上识别之后重新书写的数字”。建议给每个类别采集 10 张训练图、5 张留出图。每张重新写，避免同一张纸连续按键产生近似副本。记录作者、笔、光照和采集时间。如果研究跨人识别，应让留出集来自从未参与训练的书写者。

```bash
python -m MNIST camera --mode capture --samples captures/train
python -m MNIST camera --mode capture --samples captures/holdout
```

让绿色框内只出现一个数字，确认缩略图清楚后按真实数字键保存。退出后先清点各类数量，再决定是否需要补录。以下命令从内置普通 CNN 开始微调，训练三轮，不会改写原权重。

```bash
python -m MNIST finetune --samples captures/train --epochs 3 --out runs/pen
python -m MNIST evaluate --samples captures/holdout --out runs/pre
python -m MNIST evaluate --samples captures/holdout --weights runs/pen/last.pth --out runs/post
python -m MNIST evaluate --weights runs/pen/last.pth --out runs/standard
```

比较 `pre` 与 `post`，观察新笔迹的变化。再比较 `standard` 与原来的 98.99%，检查适应新输入是否牺牲了标准数据上的表现。微调命令不自动分验证集，所以这里使用 `last.pth`。若要调轮数或学习率，请额外留出验证组。

> **自测 12**　50 张留出图上，微调前答对 38 张，微调后答对 43 张。准确率提升多少个百分点？能否仅凭这两个总数断言，原来答对的 38 张全部保留？

### 12.2　没有摄像头也能完成的对照实验

使用第 8 章的 MLP 程序，固定学习率为 0.01，只改变训练集大小。比较 1,024 张与 4,096 张在相同更新次数下的表现。批大小都为 64，前者每轮更新 16 次，后者每轮 64 次。因此前者训练 20 轮，后者训练 5 轮，各更新 320 次。

保持验证集的 1,024 张图、种子列表和模型结构相同。在第 64、128、192、256、320 次更新时记录验证指标。小数据组每隔 4 轮取值，大数据组每轮取值。正式对照前先写下哪一组可能占优并说明理由。

![反复学习同一批 32 张图时，训练准确率和另外 256 张图的准确率产生差距](overfit.png)

这张图来自配套 Notebook 的另一项实验，说明为什么值得测新图片。反复学习 32 张图 80 次后，这批图全部答对，另外 256 张只答对 64.45%。它不能代替你上面的两组实验。

#### 提交一份别人能复查的报告

| 评分项 | 分值 | 需要提供的证据 |
| --- | ---: | --- |
| 研究问题与对照 | 20 | 比较对象、控制变量、预先选定的指标 |
| 数据与可复现性 | 25 | 样本来源、划分、随机种子、命令与版本 |
| 结果 | 25 | 每组答对数、分母、至少一张对照图或表 |
| 错例分析 | 20 | 两个具体样本，区分观察与可能原因 |
| 结论边界 | 10 | 能支持的结论、不能推广的场景、下一次验证 |

不要求新方案一定更好。若表现下降，保留记录、提出一个能被新实验否定的解释，同样可以得到完整分数。

<a id="answers"></a>
## 附录 A　自测详解

### A.1　第 1 至 6 章

#### 01　总数的差与错误的交集

设只被 CNN 答对的图片数为 x。两者都答对的部分相减抵消，因此 `x − 30 = 9899 − 9788 = 111`，解得 x 为 141。至少有 171 张的预测不同。此外，两个模型都答错时也可能选了不同的错误类别。要得到准确清单，需按相同样本下标逐张比较两种预测。

#### 02　最后一个 batch

`54000 = 843 × 64 + 48`，最后一批是 48 张。若把 48 张 28×28 的图强制重排成 64 行，每行只剩 588 个数。重排本身可能成功，但线性层期待 784 列，标签也只有 48 个。`flatten(1)` 或 `x.reshape(x.size(0), -1)` 能保留真实批大小。

#### 03　增加隐藏层宽度

第一层有 `784 × 200 + 200 = 157000` 个参数，第二层有 `200 × 10 + 10 = 2010` 个，合计 159,010。批大小变化不会改变参数数量，只会影响中间张量的大小和一次参与更新的样本数。

#### 04　正确类别换到第三项

概率仍是 0.2、0.3、0.5，损失为 `−ln(0.5) ≈ 0.6931`。梯度是 `[0.2, 0.3, −0.5]`。概率总和为 1，正确项减 1 后总和为 0。这与所有分数同时平移不改变损失相符。

#### 05　按样本数求平均

总损失为 `64 × 0.2 + 16 × 1.0 = 28.8`，按 80 张图片平均得到 0.36。直接平均两个批次会得到 0.6，高估了 0.24，因为更小的那批恰好有更大的平均损失。

#### 06　输入尺寸的连锁影响

边长依次是 30、15、13、6。展平后每张图有 `20 × 6 × 6 = 720` 个元素，现有 `fc1` 却期待 500 个。使用旧权重时应恢复原来的 28×28 输入。若有意更换网络，要重新设计并训练尺寸发生变化的层。

### A.2　第 7 至 12 章

#### 07　模式与梯度

只要退出了推理上下文且参数允许求导，`eval()` 下仍能计算梯度。但 Dropout 会保持关闭，改变训练行为。项目的 `train_epoch` 每轮开始调用 `model.train()`，`evaluate` 在评估前调用 `model.eval()`。

#### 08　何谓公平的比较

预先规定同时对两档学习率训练 20 轮，每隔 5 轮记录相同验证集上的准确率和损失。保持种子、初始参数、批次顺序、数据量和动量一致。若只给较慢的一档增加预算，回答的是“多花时间能否追上”，不能把差异仅归因于学习率。

#### 09　漏认与误报

漏认 `982 − 971 = 11` 张，误报 `977 − 971 = 6` 张。召回率为 `971 / 982 ≈ 98.88%`，精确率为 `971 / 977 ≈ 99.39%`。最怕漏掉 4 时，优先观察召回率，同时记录误报是否增加。

#### 10　已经见过的数据

旧参数可能编码了新验证图的信息，因此报告的验证分数可能偏高。换种子仍会从已经见过的 60,000 张里抽取。可以先划分再从头训练，或者找到确定未参与过去训练的新样本。保留最终测试集只用于方案确定后的评价。

#### 11　投票与平均概率

逐帧第一名是 3、3、8，多数投票选 3。平均后 3 得到 `1.03 / 3 ≈ 34.33%`，8 得到约 65.67%，因此项目会选 8。第三帧的强烈偏好超过前两帧微小的优势。

#### 12　进步是否掩盖了退步

准确率从 76% 到 86%，提高 10 个百分点。若有 2 张原本答对的图变成错误，同时修正 7 张旧错例，结果也会净增 5 张。比较时按同一文件名建立“对→对、对→错、错→对、错→错”四组，才能看清变化。

<a id="tools"></a>
## 附录 B　实验工具与资料

### B.1　遇到问题，先检查最短路径

#### 预测不符合预期

1. 先运行 `python -m MNIST predict --index 0`。默认模型应读出 7。若模块无法导入，先确认当前工作目录和 Python 解释器。
2. 查看 `--model` 和 `--weights`。传入 `--model mlp` 却给 CNN 权重，会出现参数结构不匹配。把普通 CNN 权重换成微调文件，结构仍匹配，但成绩会改变。
3. 预处理后的单图应该是 28×28，进入卷积前为 `[1, 1, 28, 28]`。对亮字黑底、已经采集好的图片，先试 `--sample`。普通照片用 `--image`。
4. 只在实时识别时异常，检查右上角的输入预览与最近五帧的历史。排除手部、纸张边缘和字迹太淡等因素。

#### 训练异常

| 现象 | 先观察什么 | 小规模验证 |
| --- | --- | --- |
| 损失长期接近 2.303 | 输入范围、标签分布、权重变化 | 用 32 张图反复训练，观察能否拟合 |
| 损失突然非有限 | 学习率、输入中是否有异常值 | 降低学习率，使用同一批图重试 |
| 训练分数高，验证分数低 | 数据是否同源、预处理是否一致 | 固定划分，对比两组图像与类别计数 |
| 成绩和上次不同 | 模型路径、设备、随机种子 | 用同一份权重在 CPU 上重复评估 |

#### 一份实验记录至少保留什么

写清研究问题、数据来源、训练与评估的划分、命令、随机种子、软件版本、设备、权重路径及选择规则。记录准确率时附上分子与分母。若只做了少量样本检查，在标题里注明样本数。

```bash
git rev-parse HEAD
python -m pip show torch torchvision
python -m unittest discover -s tests -v
```

通过测试说明相应的程序行为符合预期。它并不能证明模型在陌生设备或新书写者上也达到相同成绩。

### B.2　术语、源码与延伸阅读

| 术语 | 工作定义 | 相关章节 |
| --- | --- | --- |
| Tensor，张量 | 带有形状、数据类型和设备信息的多维数组 | 2 |
| Batch，批次 | 一次送进模型的一组样本 | 2、5 |
| Logits，原始分数 | 最后一层为各类别产生的未归一化数值 | 3、4 |
| Gradient，梯度 | 损失对参数的局部变化率组成的向量 | 4、5 |
| Epoch，轮次 | 遍历一次指定训练集 | 5、8 |
| Feature map，特征图 | 卷积核在各空间位置产生的响应 | 6 |
| Overfitting，过拟合 | 训练拟合改善，却未能同样改善未见样本表现 | 9、12 |
| State dict，状态字典 | 参数与持久缓冲区的名称到张量的映射 | 10 |

#### 读懂这个仓库

先从 [models.py](../MNIST/digits/models.py) 的 `forward` 开始，随后读 [data.py](../MNIST/digits/data.py) 与 [engine.py](../MNIST/digits/engine.py)。等你能够说出一次更新中每个张量的形状，再读 [cli.py](../MNIST/digits/cli.py) 的参数分派、[live.py](../MNIST/digits/live.py) 的交互流程和 [plots.py](../MNIST/digits/plots.py) 的报告生成。

#### 查阅一手资料

- [Torchvision 的 MNIST 数据集](https://docs.pytorch.org/vision/0.23/generated/torchvision.datasets.MNIST.html)　核对训练和测试划分的含义。
- [PyTorch 自动微分教程](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html)　理解计算图与梯度累积。
- [Conv2d](https://docs.pytorch.org/docs/2.8/generated/torch.nn.Conv2d.html) 与 [MaxPool2d](https://docs.pytorch.org/docs/2.8/generated/torch.nn.MaxPool2d.html)　核对尺寸公式与默认参数。
- [CrossEntropyLoss](https://docs.pytorch.org/docs/2.8/generated/torch.nn.CrossEntropyLoss.html) 与 [SGD](https://docs.pytorch.org/docs/2.8/generated/torch.optim.SGD.html)　核对目标格式、平均方式和动量约定。
- [保存与加载模型](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)　继续学习如何保存完整训练状态。

[返回项目](../README.md) · [简明教程](tutorial.md) · [维护手册](maintenance.md) · [配套实验](../MNIST实验课.ipynb)
