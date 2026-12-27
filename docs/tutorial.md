# 用 PyTorch 训练和评估 MNIST 分类器

[安装说明](../README.md) · [实验 Notebook](../MNIST实验课.ipynb) · [常见报错](maintenance.md)

下图是测试集下标 18 的手写数字。MLP 给 3 打了最高分，CNN 却选了 8。把测试集的 10,000 张图都算上，CNN 又比 MLP 多认对 111 张。第 5 节会把两份预测按图片逐张对齐，看看这个差数是怎么来的。

![下标 18 的原图与 MLP、CNN 的概率分布](prediction-18.png)

在仓库根目录运行命令。Python 示例可以保存为同目录的 `practice.py`，用 `python practice.py` 执行。文件名避开 `torch.py` 和 `MNIST.py`，否则导入时可能先找到自己的文件。

前五节只需要 CPU。第 6 节如果没有摄像头，可以用仓库里的 63 张图比较现有权重。

## 1. 第一批训练图

从训练集取 4 张图，看看卷积层接收的张量比原图多了哪一维。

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

每张图对应 10 个原始分数，称为 logits。第 0 列代表数字 0，以此类推。改成 `batch_size=1`，输出仍应是 `[1, 10]`。

### 一个像素怎么进入模型

同一个像素值 128，先除以 255 得到约 0.502。MLP 用这个值。CNN 还要做 `(0.502 - 0.1307) / 0.3081`，结果约为 1.205。这里用的是 MNIST 训练集的均值和标准差。原始黑色像素在 CNN 中约为 −0.424，因此输入出现负数很正常。

可以在 [data.py](../MNIST/digits/data.py) 的 `inputs` 函数找到这两种处理。不要在传入之前再手动除一次 255，否则整张图的像素会被压缩到极窄的范围。

单张图有个容易写错的地方。`images[0]` 取出的是 `[28, 28]`，`images[:1]` 得到的却是 `[1, 28, 28]`。要把一张图交给 `inputs`，用后者。处理完是 `[1, 1, 28, 28]`，两个 1 分别表示一张图和一个通道。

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

### 第一个卷积核的响应

下面显示下标 18 的原图，以及训练好的 CNN 第一层第 0 个通道的响应。每张小图各自缩放色阶，请比较轮廓和位置。

![一张 3 从 28×28 输入到 13×13 池化的中间结果](features-18.png)

卷积核在每个位置对小窗口做加权求和并加上偏置。ReLU 把负数截成 0。池化留下每个 2×2 窗口中的最大值。以池化结果的下标 `[5, 6]` 为例，对应的四个值是 1.6520、0.5248、2.1678 和 1.3486，所以这一格是 **2.1678**。在 Notebook 第 4 节可以换通道、换坐标验证。单个通道的响应不足以断定模型为什么选 8。

MLP 第一层有 784 × 100 个权重和 100 个偏置，第二层有 100 × 10 个权重和 10 个偏置，合计 79,510。CNN 第一层卷积共享权重，只有 10 × (3 × 3 + 1) = 100 个参数。整个 CNN 仍有 164,362 个参数，其中仅 `fc1` 就占 500 × 256 + 256 = 128,256 个。

把输入改成 32×32，经过两次卷积和池化后，每张图会剩下 20×6×6 = 720 个数。`fc1` 只接收 500 个数，常见的 `mat1 and mat2 shapes cannot be multiplied` 就可能出在这里。

## 3. 一次参数更新

```bash
python MNIST/代码默写.py
```

[代码默写.py](../MNIST/代码默写.py) 只跑一个批次，不保存模型。下面这段用到了脚本前面定义的 `optimizer`、`model`、`x` 和 `labels`。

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

在脚本里注释掉 `optimizer.step()` 再跑一次，最后一行会变成 0。可以在 `loss.backward()` 后打断点，这时 `model.fc3.weight.grad` 已有数值，权重却还没动。试完把 `step()` 恢复。

### 用 2,048 张图训练一个 MLP

把下面这段单独保存成 `practice.py`。训练图和验证图都从官方训练集里取，两组没有重叠。程序只打印每轮在 512 张验证图上答对的数量。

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

# 最后一层输出十个 logits，交叉熵直接用它们算损失。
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
        # 训练和验证都用 0～1 的灰度值。
        x = images.float() / 255
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(model(x), labels)
        loss.backward()
        optimizer.step()

    # 每轮用同样的 512 张图验证一次。
    model.eval()
    correct = 0
    with torch.inference_mode():
        for images, labels in check:
            logits = model(images.float() / 255)
            # 沿十个类别选最高分的下标，逐张比较后累加本批答对数。
            correct += (logits.argmax(dim=1) == labels).sum().item()
    print(f"第 {epoch + 1} 轮，答对 {correct} / {len(check.dataset)}")
```

这段代码在 CPU 上跑了三轮，依次认对 375、421 和 427 张。换机器后数字可能稍有差异。如果第二轮答对的张数比 512 还多，检查一下 `correct = 0` 是否放在了轮次循环外。

每次送入的 64 张图算一个批次（batch）。把 2,048 张训练图全部用过一次算一轮（epoch）。每轮执行 32 次 `step()`，三轮合计 96 次。PyTorch 默认累加梯度，所以每批开始前都要清掉上一批的梯度。

验证时，`logits` 的每一行对应一张图片。`argmax(dim=1)` 从每行的十个分数中挑出数字编号。如果写成 `dim=0`，选出来的就成了每个类别得分最高的那张图片在批次里的下标。

### 反复训练同一批图

[Notebook 第 7 节](../MNIST实验课.ipynb) 把训练数据减到 32 张，反复用同一批图做 80 次更新，另外取 256 张做对照。

![80 次更新后，32 张训练图全部正确，另 256 张只有 64.45% 正确](overfit.png)

第 40 步起，绿色曲线已经贴着 100% 走，单看它很难选出哪一步的参数更好。橙色曲线算的是另外 256 张图，到第 80 步只认对了 165 张。下一节训练 CNN 时，也要单独留一批图来选择权重。

## 4. 从零训练并选择权重

第一条命令用少量数据检查环境。第二条训练完整的 CNN，第三条加载它保存的 `best.pth`。如果 `runs/lesson` 已经存在，换个名字，最后一行的路径也要一起改。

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

这次训练用的是 Python 3.12、PyTorch 2.8.0+cpu 和 torchvision 0.23.0+cpu，CPU 开了两个计算线程。即使种子相同，换机器或改变并行设置也可能有细微差别。

| 轮次 | 训练损失 | 验证损失 | 验证准确率 |
| ---: | ---: | ---: | ---: |
| 1 | 0.4406 | 0.0934 | 97.17% |
| 2 | 0.1129 | 0.0684 | 98.15% |
| 3 | 0.0839 | 0.0684 | 98.22% |
| **4** | 0.0686 | **0.0514** | **98.65%** |
| 5 | 0.0561 | 0.0516 | 98.60% |

![训练损失逐轮下降，验证损失在最后一轮略有上升](training-loss.png)

第 5 轮的训练损失更低，验证损失却略有回升。因此选择第 4 轮权重，最终测试结果为 **9,870 / 10,000**。README 中 98.99% 来自仓库原有 CNN，训练历史不同。

第 1 轮的验证损失只有训练损失的五分之一左右。训练损失包含刚开始还没学到什么时的预测，验证用的是这一轮结束后的参数。另一个差别是 Dropout，训练时启用，验证时由 `model.eval()` 关闭。`torch.inference_mode()` 负责停用梯度记录。

比较学习率时，固定 `--seed`，把两次实验存到不同目录。[教材第 8 章](textbook.md#ch08) 有三组学习率的逐轮记录。用 `--weights` 加载旧参数时，先确认旧模型没用过这批验证图。

## 5. CNN 的 101 张错图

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

### 最容易漏认的是哪个数字？

内置 CNN 对 **7** 的召回率最低。真实为 7 的 1,028 张里，答对 1,010 张，漏掉 18 张，召回率为 **98.25%**。若问题换成“模型说是 7 时，有多少真的为 7”，分母就换成预测为 7 的 1,021 张，精确率为 **98.92%**。一个按行算，一个按列算。

回到下标 18 的图片。它在矩阵中为第 3 行、第 8 列贡献了 1 次计数（从 0 开始）。所有真实为 3 的图片中，有 4 张被判作 8。看到这个案例，不能直接断定模型总是分不清这两类。

<a id="compare"></a>
### 两份预测相差多少张？

只看两张混淆矩阵，查不到两个模型是不是在同一张图上犯了错。下面把同一批图交给两个模型，分别按训练时的规则处理，再按下标比较。

```python
import torch
from torch.utils.data import DataLoader
from MNIST.digits.data import inputs, mnist
from MNIST.digits.models import ROOT, WEIGHTS, build_model

test = mnist(ROOT / "data", train=False)
mlp = build_model("mlp", WEIGHTS["mlp"]).eval()
cnn = build_model("cnn", WEIGHTS["cnn"]).eval()
only_mlp = only_cnn = both_wrong = different = 0
with torch.inference_mode():
    for images, labels in DataLoader(test, batch_size=64):
        m = mlp(inputs(images, "mlp")).argmax(1)
        c = cnn(inputs(images, "cnn")).argmax(1)
        # 对同一张图，两个模型也可能各猜一个不同的错答案。
        only_mlp += ((m == labels) & (c != labels)).sum().item()
        only_cnn += ((c == labels) & (m != labels)).sum().item()
        both_wrong += ((m != labels) & (c != labels)).sum().item()
        different += (m != c).sum().item()
print(only_mlp, only_cnn, both_wrong, different)
```

输出是 `38 149 63 209`。下标 18 属于只有 MLP 答对的 38 张，下标 321 属于只有 CNN 答对的 149 张。两组相减就是开头的 `149 − 38 = 111`。

还有 63 张两个模型都错了，其中 22 张猜了不同的数字，例如下标 1039。这样，两份预测一共有 `38 + 149 + 22 = 209` 处不同。剩下 41 张连错法都一样，下标 247 的 4 就被两个模型一起认成了 2。

<a id="personal"></a>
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

普通 CNN 认对 19 张，`pro` 认对 61 张。二者相差 42 张，但这批照片可能用来训练过 `pro`。要知道微调对新写的字有没有用，得看 `captures/holdout` 那一组。

### 记录微调结果

把两次评估的 `config.json` 和 `metrics.json` 放在一起，先核对样本目录，再填表。

| 记录项 | 微调前 | 微调后 |
| --- | --- | --- |
| 权重文件 | `CNN_MNIST_model.pth` | `runs/mine/last.pth` |
| 留出目录及数量 | `captures/holdout`，共 ___ 张 | 同一份，___ 张 |
| 答对数 / 总数 | ___ / ___ | ___ / ___ |
| 最常混淆的数字对 | ___ → ___ | ___ → ___ |
| 官方测试集准确率 | 98.99% | ___ % |

如果只采集了 3 和 7，就把结论限定在这两类。如果留出集共 20 张，多答对 1 张就会上升 5 个百分点。写下答对数和总数，读者才能判断差距有多大。

### 换一个人写

保持相机和光照不变，请另一位同学再写一组数字，单独存到 `captures/other`。把上面两次 `evaluate` 的 `--samples` 都换成这个目录。对照两组混淆矩阵，看看原来容易认错的数字有没有变化。

[返回项目首页](../README.md) · [运行与维护手册](maintenance.md) · [实验课 Notebook](../MNIST实验课.ipynb)
