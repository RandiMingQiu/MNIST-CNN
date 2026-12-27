# 运行与维护

## 看懂命令和默认值

先选择任务，再选参数。`python -m MNIST --help` 列出六个任务，`python -m MNIST evaluate --help` 只显示评估可用的参数。下面的示例都从项目根目录运行。

| 参数 | 适用任务 | 省略时的行为 | 何时需要改 |
| --- | --- | --- | --- |
| `--model` | 全部 | `cnn` | `train` 另支持 `mlp`，`finetune` 另支持 `pro`，其余可选三种模型 |
| `--weights` | 需要模型的任务 | `train` 随机初始化，其余按模型名加载内置权重 | 想评估自己训练的权重，或指定热启动参数 |
| `--device` | 全部 | `auto` | 对照 CPU 结果时指定 `cpu`，也可指定 `cuda` 或 `mps` |
| `--data`、`--download` | 训练、评估、预测 | 使用 `MNIST/data`，不主动下载 | 本地数据缺失或另存时 |
| `--epochs`、`--lr` | 训练、微调 | 5 轮，训练学习率 0.01，微调 0.001 | 对照实验一次只改一项 |
| `--seed` | 训练、微调 | 42 | 对训练集重新划分或检查重复实验的波动 |
| `--batch-size` | 训练、评估、微调 | 训练和评估 64，微调 12 | 内存不足时减小 |
| `--limit` | 训练、评估、微调 | 使用全部数据 | 只验证流程时限制每个划分的图片数 |
| `--out` | 训练、评估、微调 | 在 `runs/` 下创建带时间戳的目录 | 固定实验名，目录必须尚不存在 |
| `--camera`、`--mode` | 摄像头 | 设备 0，`recognize` | `preview` 看原画面，`capture` 按数字键保存样本 |

### 三种相似的图片参数

| 参数 | 内容 | 处理方式 |
| --- | --- | --- |
| `predict --image digit.png` | 普通照片或截图 | 转灰度、判断背景、裁边、等比缩放、重心居中 |
| `predict --sample captures/7/a.png` | 采样器输出的单张图片 | 保留构图，读取为 28×28 黑底亮字 |
| `evaluate --samples captures/holdout` | 已按数字整理的整个目录 | 父目录名是真实标签，输出混淆矩阵和准确率 |

`predict` 的 `--index`、`--image` 和 `--sample` 三选一，全部省略时使用官方测试集下标 0。`--samples` 在 `camera --mode capture` 中指定写入目录，在 `finetune` 中指定训练数据，在 `evaluate` 中指定被评估的数据。

**注意目录差异**　默认采集写入 `captures/`，默认微调读取仓库的 `MNIST/MNIST_Pro_digits/`。要训练自己刚采的图片，必须在微调命令里明确指定同一路径。

```bash
python -m MNIST camera --mode capture --samples captures/train
python -m MNIST finetune --samples captures/train --out runs/personal
python -m MNIST draw --weights runs/personal/last.pth
```

## 跟踪一次预测

在编辑器里给下面四处设置断点，然后用 `python -m MNIST predict --index 18` 对照查看。以下尺寸均按单张图片计算。

1. `cli.py → classify` 取出图片和真实标签。此时 `image.shape` 为 `[28, 28]`，灰度值是 0–255 的整数。
2. `engine.py → predict` 增加 batch 维，再进入 `data.py → inputs` 增加通道维并归一化。现在是 `[1, 1, 28, 28]`。
3. `models.py → CNN.forward` 返回 `[1, 10]` 的原始分数。此处不要添加 softmax，训练时的交叉熵需要原始分数。
4. `engine.py → predict` 取出第一行并调用 softmax，返回长度为 10 的概率向量。`classify` 用 `topk(3)` 同时取得分数和类别编号。

若从自己的照片开始，在第 1 步先进入 `prepare_digit`。若使用采集样本，改看 `read_sample`。在怀疑模型出错之前，先检查送进去的 28×28 图片是否还看得出原数字。

## 如何确认读到了自己的权重

以下示例使用新的输出目录。训练和评估必须使用相同的模型结构。

```bash
python -m MNIST train --model mlp --epochs 1 --limit 256 --out runs/check-train
python -m MNIST evaluate --model mlp --weights runs/check-train/best.pth --limit 100 --out runs/check-eval
```

打开 `runs/check-eval/config.json`。检查 `model` 为 `mlp`，`weights` 指向刚才的 `best.pth`。再看 `metrics.json`，`count` 应为 100，`correct` 是答对数，`accuracy` 是 0 到 1 的比例。删掉两条命令中的 `--limit` 并更换两个实验目录名，即可用完整数据重复这次实验。


## 修改代码时从哪里开始

| 文件 | 负责的内容 | 修改后要检查 |
| --- | --- | --- |
| [models.py](../MNIST/digits/models.py) | MLP、CNN、内置权重表和加载 | 原权重能否严格加载，输出是否为 `[B, 10]` |
| [data.py](../MNIST/digits/data.py) | 数据划分、按批归一化、自采标签和裁剪 | 不同背景、空白输入、只含部分类别的数据 |
| [engine.py](../MNIST/digits/engine.py) | 训练一轮、评估、单图预测 | 小尾批次的加权损失，混淆矩阵的行列含义 |
| [cli.py](../MNIST/digits/cli.py) | 命令参数、设备、训练和输出目录 | `--help`、默认值、输出文件及旧入口 |
| [live.py](../MNIST/digits/live.py) | 鼠标手写板、摄像头和采样 | 空白帧不预测，退出时释放设备，保存的图不含提示框 |
| [plots.py](../MNIST/digits/plots.py) | 无窗口绘图 | 即使没有错例也能导出报告 |

`pro` 与 `cnn` 共用结构，仅初始权重不同。改动层名或参数尺寸会让历史权重无法严格加载。需要试新架构时建议单独增加模型，保留旧类。加载仅接受可信来源的 PyTorch `state_dict`，先映射到 CPU 并启用 `weights_only=True`。

## 旧文件名对照

原有脚本仍可在仓库根目录通过 `python MNIST/文件名.py` 运行，也可以在 `MNIST/` 内直接运行。它们把参数转给统一入口。新教程一律在根目录运行 `python -m MNIST`。

| 脚本 | 等价子命令 |
| --- | --- |
| `Mnist_train.py` | `train --model mlp --epochs 15` |
| `Mnist_predict.py` | `predict --model mlp --index 12` |
| `CNN_MNIST_train.py` | `train` |
| `CNN_MNIST_fix.py` | `finetune --model pro` |
| `模型大规模测试.py` | `evaluate`，比较多个模型时分别运行并指定 `--model` 或 `--weights` |
| `摄像头测试.py` | `camera --mode preview` |
| `摄像头优化.py` | `camera` |
| `CNN_MNIST前端模块.py` | `camera --model pro` |
| `MNIST采样脚本.py` | `camera --mode capture`，默认写到 `captures/` |
| `代码默写.py` | 独立的单批次练习，不自动启动长训练 |

训练默认从零开始。要延续旧参数，显式传入 `--weights MNIST/CNN_MNIST_model.pth`。新文件保存在实验目录，优化器动量不会从历史权重恢复。默认数据、内置权重和输出目录都相对项目定位，手动传入的相对路径按当前工作目录解析。

## 常见问题

| 终端或 Notebook 中看到的提示 | 先检查 | 解决办法 |
| --- | --- | --- |
| `No module named 'torch'` | 编辑器内核与终端是否使用同一解释器 | 两边分别执行 `import sys` 和 `print(sys.executable)`，选择装过依赖的内核 |
| `No module named 'MNIST'` | 当前目录是否包含 `MNIST/__main__.py` | 回到仓库根目录，避免在同名子目录运行模块命令 |
| `mat1 and mat2 shapes cannot be multiplied` | 展平后的最后一维是否为 500 或 784 | CNN 确认输入是 28×28，MLP 确认保留 batch 维 |
| `输出目录已存在` | 是否重复了上一次的 `--out` | 换一个目录名，或者省略 `--out` 自动命名 |
| `未检测到清晰的笔迹` | 对比度、纸面阴影和笔画粗细 | 换粗笔、让纸面受光均匀并裁掉无关背景 |
| `未找到样本` | 路径是否是数字目录的父目录 | 格式应为 `captures/train/7/a.png`，传入 `captures/train` |


- **缺少数据文件**　完整仓库可离线使用。需要重新下载时执行 `python -m MNIST predict --data runs/data --download`，后续命令也传 `--data runs/data`。
- **模型结构不匹配**　MLP 的权重要配合 `--model mlp` 使用。CNN 和微调版可以互换结构。检查路径是否指向单个权重文件。
- **想用 GPU**　根据 [PyTorch 对应版本安装说明](https://pytorch.org/get-started/previous-versions/) 选择与本机驱动匹配的构建。`--device auto` 依次尝试 CUDA、Apple MPS 和 CPU。遇到设备不支持的算子可用 `--device cpu`。
- **摄像头打不开**　先用 `camera --mode preview` 排除识别环节，检查系统相机权限、其他应用占用及 `--camera 0` 和 `--camera 1`。Linux 无图形桌面时改用 `predict --image`。
- **摄像头识别不稳**　右上角应能看到干净的亮色数字和黑色背景。避开阴影、纸张边缘和反光，换粗笔再试。识别显示最近最多 5 帧的平均概率，移开纸张出现空白帧会清空历史。
- **训练后预测不变**　确认预测命令指定了本次实验的 `--weights`。如果使用 `--limit`，先去掉限制重新做完整训练。

## 本地检查

```bash
python -m pip check
python -m unittest discover -s tests -v
python -m pip install ruff
python -m ruff check MNIST tests
python -m ruff format --check MNIST tests
```

基础测试覆盖数据处理、权重兼容、训练与微调、评估报告。安装 `requirements-camera.txt` 后还会执行 OpenCV 测试，使用模拟事件和合成画面，无需真实设备。没有安装时这组测试会标记为跳过。要检查真实桌面交互，手动确认手写、清空、退出和摄像头预览均正常。

`runs/`、`captures/` 和 `.venv/` 已加入忽略规则。采集时只保存按下数字键那一帧的预处理结果，请在分享实验前检查图片和配置中包含的本地路径。
