# 用 PyTorch 学手写数字识别

MNIST-CNN 实验教材　RandiMingQiu

[下载 PDF](textbook.pdf) · [项目首页](../README.md) · [配套 Notebook](../MNIST实验课.ipynb) · [命令与排错](maintenance.md)

测试集里有一张 3，MLP 认对了，CNN 却把它认成了 8。第 2 章会取出它的一小块像素，第 6 章再看卷积和池化留下了哪些笔画。中间几章只用纸笔和几行 Python，算一遍分类器怎么更新权重。

在仓库根目录运行命令。每段 Python 示例可以单独存为 `practice.py`，用 `python practice.py` 执行。第 10 章读配置文件前，先运行该节的训练和评估命令。自测题的解答在附录 A。

| 章节 | 内容 |
| --- | --- |
| [01　分类与误判](#ch01) | 同一张图，MLP 选 3，CNN 选 8 |
| [02　像素与批次](#ch02) | 灰度值、张量形状和数据划分 |
| [03　线性层与 MLP](#ch03) | 两个像素的加权和 |
| [04　交叉熵与梯度](#ch04) | 从类别概率算到权重梯度 |
| [05　训练循环](#ch05) | 学习率、动量和一次参数更新 |
| [06　卷积与池化](#ch06) | 滑动窗口和特征图 |
| [07　CNN 的结构](#ch07) | 参数量和 Dropout |
| [08　学习率实验](#ch08) | 三档学习率，九次训练 |
| [09　选权重和读错例](#ch09) | 验证损失与混淆矩阵 |
| [10　保存和复现](#ch10) | 核对重新加载后的分数 |
| [11　照片和摄像头](#ch11) | 裁边、居中和多帧平均 |
| [12　微调实验](#ch12) | 用新写的数字检验微调效果 |
| [附录 A　自测详解](#answers) | 12 道题的计算过程 |
| [附录 B　实验工具](#tools) | 排错、术语和参考资料 |

<a id="ch01"></a>
## 第 1 章　分类与误判

### 1.1　测试集里的第 19 张图

MNIST 每张图只有一个数字。分类器给 0 到 9 各打一个分，分数最高的就是预测结果。这里没有“空白”这个选项。直接把一张白纸送进网络，它照样会选一个数字。这也是摄像头程序在调用模型前先检查笔迹的原因。

#### 用两份权重识别同一张图

下面用 Python 3.12。下载了 ZIP 的话，解压后进入同时有 `README.md` 和 `MNIST/` 的目录，从第三行开始。

```bash
git clone https://github.com/RandiMingQiu/MNIST-CNN.git
cd MNIST-CNN
python -m venv .venv
```

Windows PowerShell 用 `.\.venv\Scripts\Activate.ps1` 激活环境，macOS 或 Linux 用 `source .venv/bin/activate`。只用 CPU 时可按 [README](../README.md) 的说明先装 CPU 版 PyTorch。

```bash
python -m pip install -r requirements.txt
python -m MNIST predict --index 0
python -m MNIST predict --index 18 --model mlp
python -m MNIST predict --index 18 --model cnn
```

依赖装好后，图片和权重都能从本地读。第一条预测用测试集的第一张图，标签和预测都应为 7。后两条读的是同一张 3。下标从 0 开始，所以第 19 张图要写成 `--index 18`。

#### 终端里的三个百分数

程序只打印得分最高的三个数字，百分数却按全部十类计算。把三个数加起来，通常会小于 100%。即使第一名显示 100.00%，也可能只是四舍五入的结果。

> 书里的预测默认用仓库自带的权重。训练示例会另建模型，第 12 章微调时才从已有权重开始更新。

### 1.2　模型选了 8，标签却写着 3

![测试图 18 和两个模型给出的十类分数](prediction-18.png)

看原图左边，上半段的笔画往回钩，下半段也快接上了。MLP 给 3 的概率是 97.67%。CNN 给 3 的只有 27.97%，给 8 的却有 69.55%。单看这张图，还判断不了到底是哪一笔影响了分类。

#### 一张图的分数和一万张图的准确率

| 名称 | 图 18 的 CNN 结果 | 含义 |
| --- | --- | --- |
| 标签 | 3 | 数据集提供的参考答案 |
| 预测 | 8 | 十个原始分数中最大值的位置 |
| 最高类别概率 | 69.55% | 当前模型在这张图上分配给 8 的概率 |
| 测试集准确率 | 98.99% | 固定模型在 10,000 张图中答对的比例 |

MLP 在测试集上认对 9,788 张，CNN 认对 9,899 张。两者相差 111 张。下标 18 提醒我们，换用 CNN 后，原来答对的图也会有一部分答错。

再试下标 247。标签是 4，两个模型都选了 2，MLP 给 2 的概率高达 99.15%。如果想知道“打出 99% 的时候有多准”，可以把分数在 99% 附近的图挑出来，数一数其中有多少张真的认对了。

> **自测 01**　逐张核对后，发现只有 MLP 答对的图共 38 张。那么只有 CNN 答对的有多少张？两个模型都答错时，还有没有可能给出不同答案？

<a id="ch02"></a>
## 第 2 章　像素与批次

### 2.1　手写 3 里面的 36 个像素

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

切片包含起点，不含终点。`image[6:12, 11:17]` 取到 6 行、6 列。原图的 `image[7, 14]` 就在小块的 `[1, 3]` 处，灰度值为 128。这里两个下标依次是行和列。

#### 为什么要变成浮点数

MLP 把这个 128 除以 255，得到约 0.502。CNN 接着算 `(0.502 − 0.1307) / 0.3081 ≈ 1.205`。黑色背景原来是 0，算完变成了 −0.424。原来存像素用的 `uint8` 既装不下负数，也装不下小数。

0.1307 和 0.3081 对应训练集缩放后的统计量。若每张图都重新计算自己的均值和标准差，输入规则就变了。项目在 [data.py](../MNIST/digits/data.py) 统一执行转换。传入已经除过 255 的值，会让前景和背景的差异再缩小 255 倍。

### 2.2　54,000 张图能分成多少批

`Dataset` 按下标给出一张图和它的标签。`DataLoader` 把这些图分批送进网络。每批 64 张时，除最后一批外，训练循环每更新一次参数就用掉 64 张图。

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

拿一张只有两个像素的图做例子。缩放后 `x = [0.2, 0.8]`，两个像素的权重分别是 0.5 和 −0.25，偏置为 0.3。

加权求和得到 `z = 0.5 × 0.2 − 0.25 × 0.8 + 0.3 = 0.2`。第一个像素变亮，输出就增大。第二个像素变亮，输出反而减小。两个像素都为零时，输出等于偏置。

再过一层 ReLU，取 `max(0, z)`。这里输出仍是 0.2。把偏置改成 −0.3，z 就变成 −0.4，经过 ReLU 后只剩 0。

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

这里故意用了全零输入。此时第一层的 `X @ W.T` 全为 0，三个样本都得到同一个偏置向量。把第一张图的一个像素改成 1，再看哪几行输出会变。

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

### 4.2　交叉熵对每个分数的梯度

上例给正确类别的概率只有 0.3。把它的原始分数稍微调高一点，损失会下降多少？这个变化率就是损失对该分数的偏导数。

#### 从损失推到输出层

用 `zᵢ` 表示类别 i 的分数，`S` 表示所有 `exp(zᵢ)` 的和，标签为 y。把 softmax 的分母单独写出来，求导会容易些。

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

#### 算到输出层的一个权重

假设类别 1 的分数由 `z₁ = w × h + b` 得到，输入特征 h 为 0.8。分数对 w 的导数是 0.8。按链式法则，损失对 w 的导数为 `−0.7 × 0.8 = −0.56`。批量使用默认平均损失时，还要对所有样本的贡献取平均。

> **自测 04**　保持三个分数不变，把标签改成 2。算出交叉熵、三个分数的梯度以及它们的和。为什么梯度的和应为 0？

<a id="ch05"></a>
## 第 5 章　训练循环

### 5.1　前两步 SGD 更新

上一章得到某个权重的梯度 −0.56。若目前权重为 0.5，学习率为 0.1，一步普通随机梯度下降（SGD）后，`w = 0.5 − 0.1 × (−0.56) = 0.556`。梯度指出局部变化趋势，学习率决定沿这个方向走多远。

#### 第二步梯度为正，权重为什么还在增加

训练命令用的是带动量的 SGD，动量系数为 0.9，没开权重衰减和 Nesterov 加速。第一步把梯度存进动量缓冲区。第二步取出上一次的值，乘以 0.9，再加上这一次的梯度。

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

### 5.2　用 256 张图训练一轮

把这段代码保存为 `practice.py`。每批 64 张，跑完一轮刚好更新四次。所有计算都在 CPU 上进行，权重只留在内存里。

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

一次运行打印了 `256 2.3086`。如果十类各占 0.1，交叉熵就是 `−ln(0.1) ≈ 2.303`。这四批的平均损失与它接近。

#### 在 backward() 和 step() 之间打断点

在 `backward()` 前检查 `model.fc2.weight.grad`，因为刚刚清空，它应为 `None`。在反向传播后，它变成和权重同形的张量。要比较更新前后，需在 `step()` 之前保存 `model.fc2.weight.detach().clone()`。只用 `detach()` 会共享底层存储，参数变化也会出现在“旧值”里。

损失默认是批内平均数，乘以当前批大小再累计可以正确处理最后一个小批次。[engine.py](../MNIST/digits/engine.py) 将累计值留在计算设备上，整轮结束才读取标量，减少 GPU 等待。

> **自测 05**　第一批有 64 张，平均损失 0.2。第二批只有 16 张，平均损失 1.0。求所有样本的平均损失。若把两批等权平均，会高估还是低估？

<a id="ch06"></a>
## 第 6 章　卷积与池化

### 6.1　用一个 3×3 的核找边缘

下面这个小窗口左暗右亮。要测出左右两边的亮度差，可以给左列乘 −1，右列乘 1，中间一列乘 0。把这九个系数排起来，就是右边的卷积核。实际训练中，系数由网络从图片里学出来。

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

### 6.2　26×26 的特征图如何缩到 13×13

![数字 3 经过卷积、ReLU 和最大池化后的结果](features-18.png)

上图取自训练好的 CNN 第一层的第 0 个通道。四幅图各自缩放了颜色范围。亮色表示该图内响应较高的位置，不能用不同图的颜色直接比较绝对数值。

#### 卷积输出的边长

当膨胀率为 1，输入边长为 n，两侧各补 p 个像素，窗口宽度为 k，移动步长为 s，输出边长为 `floor((n + 2p − k) / s) + 1`。floor 表示向下取整。最后的加 1 来自第一个合法窗口。

本项目中，第一层卷积从 28 得到 26。最大池化窗口为 2×2，步长为 2，从 26 得到 13。第二层卷积得到 11，下一次池化得到 5。11 不能被 2 整除，最后一个不完整的窗口被舍去。

#### 最大池化的反向传播

看第 0 个通道的 `[5, 6]`。池化前对应的四个数依次是 1.6520、0.5248、2.1678、1.3486。最大值是第三个，所以输出为 2.1678。反向传播时若下一层传来 0.4，只有第三项收到 0.4，另外三项在这个窗口里都收到 0。

池化缩小空间尺寸，也丢掉了小区域内其余像素的强弱和精确位置。细小的开口有时能帮助区分 3 和 8。要判断池化有没有影响这种细节，需要实际比较不同网络，不能由这一幅特征图断言。

> **自测 06**　把输入改成 32×32，其他设置不变。两次卷积和两次池化后，依次写出四个边长。为什么模型的第一个全连接层会报尺寸错误？

<a id="ch07"></a>
## 第 7 章　CNN 的结构

### 7.1　逐层检查尺寸与参数量

把一次输入从 1 张换成 64 张，中间结果会多出 63 份，卷积核却还是原来那几组。下表按单张图列出各层输出，最右一列统计整层的参数。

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
    # 展平后的 500 个数要和 fc1 的输入宽度对上。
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

#### eval() 和 inference_mode() 各管哪一步

- `model.train()` 和 `model.eval()` 控制依赖工作模式的层。评估模式下仍可计算梯度。
- `torch.inference_mode()` 省去梯度记录。即使在这个代码块里，`net.train()` 仍会让 Dropout 随机丢弃一部分激活。

这次 CPU 运行中，训练模式下两次输出的最大差值约为 9.08，换成评估模式后是 0。只比较第一名，很容易漏掉其余九个分数的变化。

> **自测 07**　如果在每次验证后忘记切回训练模式，后续训练还有梯度吗？对这个 CNN 的 Dropout 会有什么影响？先在 [engine.py](../MNIST/digits/engine.py) 找到避免这一问题的代码。

<a id="ch08"></a>
## 第 8 章　学习率实验

### 8.1　同一个 MLP，三档学习率

让 MLP 分别用 0.001、0.01 和 0.1 训练五轮，比较第 5 轮的验证准确率。即使中间某轮得分更高，也按同一轮的结果比较。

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

### 8.2　第 5 轮的结果

![三种学习率在五轮训练中的平均验证准确率，阴影表示三次实验的最小值到最大值](lr-study.png)

实线为三个种子的平均验证准确率，阴影是各轮的最小值至最大值。下表是第 5 轮结果，完整的 [45 条实验记录](lr-study.csv) 可下载后逐项核对。实验环境为 Python 3.12、PyTorch 2.8.0 CPU 版，使用两个计算线程。

| 学习率 | 种子 7 | 种子 17 | 种子 27 | 平均准确率 |
| ---: | ---: | ---: | ---: | ---: |
| 0.001 | 763 | 760 | 747 | 73.89% |
| 0.01 | 917 | 913 | 923 | 89.62% |
| 0.1 | 943 | 952 | 951 | 92.64% |

各次实验分母都是 1,024。学习率 0.1 在这三个种子下都优于 0.01。以种子 17 为例，它在第 2、3、4 轮分别答对 940、919、941 张，出现过回落。仅报告最好的一轮会隐藏这种变化。

#### 阴影为什么忽宽忽窄

每条线都只画了三次训练的平均值。阴影越宽，说明三个种子跑出的结果相差越大。它们共用同一批验证图，阴影只表示实测范围。换成 CNN，或把训练时间延长到 20 轮，学习率的排序还得重新测。

> **自测 08**　如果想研究训练轮数增加后 0.001 能否追上 0.01，应如何修改实验？为什么不宜只给 0.001 额外的训练机会，再宣称它在相同预算下表现更好？

<a id="ch09"></a>
## 第 9 章　选权重和读错例

### 9.1　为什么 best.pth 留下了第 4 轮

这次用 54,000 张训练图训练 CNN，另留 6,000 张作验证。若输出目录已经存在，换一个名字，第二条命令中的权重路径也要一起改。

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

第 4 轮的验证损失最低，所以 `best.pth` 里是第 4 轮参数，`last.pth` 里是第 5 轮参数。两轮验证损失只差约 0.00014。要判断模型是否开始过拟合，还得看后面几轮的走势。

这次第 4 轮权重在官方测试集上答对 9,870 张。项目随附的普通 CNN 答对 9,899 张。两份权重来自不同训练过程，核对成绩时要同时记下加载路径。

### 9.2　从混淆矩阵定位最常漏认的数字

运行 `python -m MNIST evaluate --out runs/book-report`。这次省略 `--weights`，读的是仓库原有的 CNN。左图按行列出真实数字，列表示预测结果，空白处是 0。

![内置 CNN 的混淆矩阵及前十二张错例](cnn-evaluation.png)

#### 以数字 7 为例

- 真实为 7 的行合计 1,028 张，主对角线为 1,010。召回率为 `1010 / 1028 ≈ 98.25%`。它回答有多少真实的 7 被找到了。
- 预测为 7 的列合计 1,021 张。精确率为 `1010 / 1021 ≈ 98.92%`。它回答模型说是 7 时有多可靠。
- F1 是两者的调和平均，这里可直接算成 `2 × 1010 / (1028 + 1021) ≈ 98.58%`。

数字 7 的召回率在十类中最低。看右侧错例时要记住，图中只展示按数据顺序遇到的前 12 张。它们不能代表全部 101 张错例的类别占比。完整计数保存在 `runs/book-report/metrics.json`。

> **自测 09**　真实为 4 的 982 张中答对 971 张，一共 977 张被预测为 4。算出漏认数、误报数、召回率和精确率。若你的任务最怕漏掉数字 4，应该优先观察哪一项？

<a id="ch10"></a>
## 第 10 章　保存、加载与复现

### 10.1　重新加载后，80 个分数还相同吗

一个 `state_dict` 是从参数名和持久缓冲区名到张量的映射。权重文件并没有完整描述输入怎样预处理，也没有保存 Python 的 `forward` 实现。恢复模型需要匹配的网络结构以及相同的预处理规则。

取 8 张图，每张图对应 10 个分数。把模型保存到临时目录，再建一个模型读回这些参数。代码结束时会自动清理临时文件。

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

这次在 CPU 上，两组输出的形状都是 `[8, 10]`，最大绝对差为 0。对这 8 张图，保存前后连分数都一样。模型本身准不准，仍要看它和真实标签的差距。

#### 为什么两个 CNN 文件能互换

`cnn` 和 `pro` 使用同一套层名和张量形状，区别在于参数值。MLP 与 CNN 的参数形状不同，不能靠改文件名转换。项目读取可信来源的参数字典时指定 `weights_only=True`，并先映射到 CPU。

### 10.2　复现预测和重新训练

重算已有权重的准确率，要核对模型结构、参数文件、预处理和测试样本。要从头练出相近的模型，还得记下随机种子、批次顺序、设备和选取最佳轮次的规则。

#### 检查点与热启动

项目通过 `--weights` 加载已有参数，之后创建新的 SGD 优化器。这叫热启动。上一轮的动量、训练进度和随机数状态不会自动恢复。如果需要精确接着中断点训练，还需要保存这些状态，以及用到的学习率调度器状态。

```bash
python -m MNIST train --model mlp --epochs 1 --limit 256 --out runs/a
python -m MNIST evaluate --model mlp --weights runs/a/best.pth --limit 100 --out runs/b
```

打开 `runs/b/config.json`，核对模型名和权重路径。这里用 `--limit 100` 只测了前 100 张，所以混淆矩阵里的计数加起来应当是 100。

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
## 第 11 章　照片和摄像头

### 11.1　先看模型收到的图片

在 MNIST 里，数字居中，笔画亮，背景暗。换成手机拍的白纸黑字，明暗反了，画面里可能还有桌面、阴影和纸边。训练时和使用时看到的图像分布变了，这叫分布偏移。

#### 什么时候用 --sample，什么时候用 --image

| 入口 | 适合输入 | 程序会做什么 |
| --- | --- | --- |
| `--index` | 官方测试图 | 直接取原始像素和标签 |
| `--sample` | 已采集的黑底亮字图 | 转灰度并统一尺寸，保留构图 |
| `--image` | 自己的单个数字照片 | 判断前景、裁边、缩放和居中 |

没有相机也可以试。把一张 MNIST 图反色，贴到白底右侧，再交给处理照片的函数。输出应该是 28×28，灰度范围从 0 到 255。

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

### 11.2　摄像头里的五帧平均

安装交互依赖后，先确认能够看到画面，退出预览再启动识别。按 `q` 或 Esc 退出。外接相机可尝试 `--camera 1`。无摄像头时可运行 `python -m MNIST draw`，按住鼠标左键书写，按 `c` 清空。

```bash
python -m pip install -r requirements-camera.txt
python -m MNIST camera --mode preview
python -m MNIST camera
```

#### 一帧画面经过 [live.py](../MNIST/digits/live.py) 时发生了什么

1. 从短边长度的一半确定中心正方形。若画面宽 640、高 480，区域边长为 240，左上角坐标为 (200, 120)。先截取，再画绿色框，以免框线混入输入。
2. 由 BGR 转灰度，用 5×5 高斯模糊降低局部噪点。最大与最小灰度之差不足 35 时跳过这一帧。
3. 用 Otsu 方法按灰度直方图选择阈值，反转白纸黑字。若前景占比不在 0.5% 到 65% 之间，程序不输出数字。阈值是当前项目的经验设置。
4. 将有效图像变为 28×28。根据右上角预览判断笔迹是否完整。若预览只剩一条纸边，先调整构图。
5. 对最近最多五个有效帧的十类概率逐项取平均。遇到空白帧就清空历史，避免旧数字影响下一次书写。

#### 平滑有什么代价

先写 1，马上换成 7。头几帧里，旧的 1 可能还占多数，显示会慢半拍。再试一次，这次换字时把纸移开，让取景框空一帧。程序清掉了旧分数，新数字就不需要等前几帧移出队列。

> **自测 11**　只考虑 3 和 8 两类。连续三帧给 3 的概率为 0.51、0.51、0.01，剩余概率都给 8。按每帧第一名多数投票会选谁？按项目的平均概率会选谁？

<a id="ch12"></a>
## 第 12 章　微调实验

### 12.1　换一张纸，重新写一遍

仓库里的 63 张自采图中，普通 CNN 认对 19 张，微调版认对 61 张。旧模型可能在微调时就见过这些图。要测新写的字，重新采两组，训练用一组，另一组留到最后再打开。

#### 100 张训练，50 张测试

每个数字写 15 次，前 10 次放进训练目录，后 5 次放进留出目录。连按 15 次快门只会得到同一笔迹的近似副本。记下用的笔、光照和拍摄时间。想测换人后是否还认得，就请另一位没提供过训练图的人来写留出组。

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

### 12.2　不用相机，比较两种训练集大小

使用第 8 章的 MLP 程序，固定学习率为 0.01，只改变训练集大小。比较 1,024 张与 4,096 张在相同更新次数下的表现。批大小都为 64，前者每轮更新 16 次，后者每轮 64 次。因此前者训练 20 轮，后者训练 5 轮，各更新 320 次。

保持验证集的 1,024 张图、种子列表和模型结构相同。在第 64、128、192、256、320 次更新时记录验证指标。小数据组每隔 4 轮取值，大数据组每轮取值。正式对照前先写下哪一组可能占优并说明理由。

![反复学习同一批 32 张图时，训练准确率和另外 256 张图的准确率产生差距](overfit.png)

上图是 [Notebook](../MNIST实验课.ipynb) 中更小的一组实验。把 32 张图反复训练 80 次，模型把它们全认对了，另取 256 张却只认对 165 张。这里也只比较两组模型在留出图片上的表现。

#### 每隔 64 步记一次结果

| 更新次数 | 1,024 张组的轮次 | 4,096 张组的轮次 | 两组各答对多少张 |
| ---: | ---: | ---: | --- |
| 64 | 4 | 1 | ____ / 1,024 和 ____ / 1,024 |
| 128 | 8 | 2 | ____ / 1,024 和 ____ / 1,024 |
| 192 | 12 | 3 | ____ / 1,024 和 ____ / 1,024 |
| 256 | 16 | 4 | ____ / 1,024 和 ____ / 1,024 |
| 320 | 20 | 5 | ____ / 1,024 和 ____ / 1,024 |

每个种子各填一张表。若两组只差几张，按相同下标找出一组认对、另一组认错的图片，再看换种子后是不是同样几张。

<a id="answers"></a>
## 附录 A　自测详解

### A.1　第 1 至 6 章

#### 01　相差 111 张，答案却有 209 处不同

设只有 CNN 答对的图片数为 x，则 `x − 38 = 9899 − 9788 = 111`，所以 x 为 149。两组共 187 张。还有 63 张两者都答错，其中 22 张错得不一样，总计 `187 + 22 = 209` 处不同。[教程第 5 节](tutorial.md#compare) 给出了逐张统计的代码。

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

#### 08　两档学习率都训练 20 轮

预先规定同时对两档学习率训练 20 轮，每隔 5 轮记录相同验证集上的准确率和损失。保持种子、初始参数、批次顺序、数据量和动量一致。若只给较慢的一档增加预算，回答的是“多花时间能否追上”，不能把差异仅归因于学习率。

#### 09　漏认与误报

漏认 `982 − 971 = 11` 张，误报 `977 − 971 = 6` 张。召回率为 `971 / 982 ≈ 98.88%`，精确率为 `971 / 977 ≈ 99.39%`。最怕漏掉 4 时，优先观察召回率，同时记录误报是否增加。

#### 10　已经见过的数据

旧参数可能编码了新验证图的信息，因此报告的验证分数可能偏高。换种子仍会从已经见过的 60,000 张里抽取。可以先划分再从头训练，或者找到确定未参与过去训练的新样本。保留最终测试集只用于方案确定后的评价。

#### 11　投票与平均概率

逐帧第一名是 3、3、8，多数投票选 3。平均后 3 得到 `1.03 / 3 ≈ 34.33%`，8 得到约 65.67%，因此项目会选 8。第三帧的强烈偏好超过前两帧微小的优势。

#### 12　哪些图片的预测变了

准确率从 76% 到 86%，提高 10 个百分点。若有 2 张原本答对的图变成错误，同时修正 7 张旧错例，结果也会净增 5 张。比较时按同一文件名建立“对→对、对→错、错→对、错→错”四组，才能看清变化。

<a id="tools"></a>
## 附录 B　实验工具与资料

### B.1　预测和训练排错

#### 预测不符合预期

1. 先运行 `python -m MNIST predict --index 0`。默认模型应读出 7。若模块无法导入，先确认当前工作目录和 Python 解释器。
2. 查看 `--model` 和 `--weights`。传入 `--model mlp` 却给 CNN 权重，会出现参数结构不匹配。把普通 CNN 权重换成微调文件，结构仍匹配，但成绩会改变。
3. 预处理后的单图应该是 28×28，进入卷积前为 `[1, 1, 28, 28]`。对亮字黑底、已经采集好的图片，先试 `--sample`。普通照片用 `--image`。
4. 只在实时识别时异常，检查右上角的输入预览与最近五帧的历史。排除手部、纸张边缘和字迹太淡等因素。

#### 训练异常

| 现象 | 先观察什么 | 小规模验证 |
| --- | --- | --- |
| 损失长期接近 2.303 | 输入范围、标签分布、权重变化 | 用 32 张图反复训练，观察能否拟合 |
| 损失出现 NaN 或无穷大 | 学习率、输入中是否有异常值 | 降低学习率，使用同一批图重试 |
| 训练分数高，验证分数低 | 数据是否同源、预处理是否一致 | 固定划分，对比两组图像与类别计数 |
| 成绩和上次不同 | 模型路径、设备、随机种子 | 用同一份权重在 CPU 上重复评估 |

#### 保留实验环境和命令

除了训练命令，记下数据划分、随机种子、设备和最后加载的权重文件。下面三条命令分别打印 Git 提交号、依赖版本和测试结果。下载的 ZIP 没有 Git 历史，可以跳过第一条。

```bash
git rev-parse HEAD
python -m pip show torch torchvision
python -m unittest discover -s tests -v
```

交互测试用合成画面。换摄像头后，还需要在实际光照下检查右上角的笔迹预览。

### B.2　术语、源码与延伸阅读

| 术语 | 含义 | 相关章节 |
| --- | --- | --- |
| Tensor，张量 | 带有形状、数据类型和设备信息的多维数组 | 2 |
| Batch，批次 | 一次送进模型的一组样本 | 2、5 |
| Logits，原始分数 | 最后一层为各类别产生的未归一化数值 | 3、4 |
| Gradient，梯度 | 损失对参数的局部变化率组成的向量 | 4、5 |
| Epoch，轮次 | 遍历一次指定训练集 | 5、8 |
| Feature map，特征图 | 卷积核在各空间位置产生的响应 | 6 |
| Overfitting，过拟合 | 训练拟合改善，却未能同样改善未见样本表现 | 9、12 |
| State dict，状态字典 | 参数与持久缓冲区的名称到张量的映射 | 10 |

#### 源码位置

[models.py](../MNIST/digits/models.py) 定义网络，[data.py](../MNIST/digits/data.py) 处理图片，[engine.py](../MNIST/digits/engine.py) 训练和评估。[cli.py](../MNIST/digits/cli.py) 解析命令行参数。要改取景框，找 [live.py](../MNIST/digits/live.py) 的 `camera_input`。评估图的布局在 [plots.py](../MNIST/digits/plots.py)。

#### PyTorch 文档

- [Torchvision 的 MNIST 数据集](https://docs.pytorch.org/vision/0.23/generated/torchvision.datasets.MNIST.html)　核对训练和测试划分的含义。
- [PyTorch 自动微分教程](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html)　理解计算图与梯度累积。
- [Conv2d](https://docs.pytorch.org/docs/2.8/generated/torch.nn.Conv2d.html) 与 [MaxPool2d](https://docs.pytorch.org/docs/2.8/generated/torch.nn.MaxPool2d.html)　核对尺寸公式与默认参数。
- [CrossEntropyLoss](https://docs.pytorch.org/docs/2.8/generated/torch.nn.CrossEntropyLoss.html) 与 [SGD](https://docs.pytorch.org/docs/2.8/generated/torch.optim.SGD.html)　核对目标格式、平均方式和动量约定。
- [保存与加载模型](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)　继续学习如何保存完整训练状态。

[返回项目](../README.md) · [简明教程](tutorial.md) · [维护手册](maintenance.md) · [配套实验](../MNIST实验课.ipynb)
