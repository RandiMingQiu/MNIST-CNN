# 运行与维护

## 命令行参数

在仓库根目录运行 `python -m MNIST --help` 查看子命令。要查某个命令的参数，把 `--help` 放在命令后面，例如 `python -m MNIST evaluate --help`。

| 参数 | 适用任务 | 省略时的行为 | 何时需要改 |
| --- | --- | --- | --- |
| `--model` | 全部 | `cnn` | `train` 另支持 `mlp`，`finetune` 另支持 `pro`，其余可选三种模型 |
| `--weights` | 训练、微调、评估、预测、手写板和相机识别 | `train` 随机初始化，其余按模型名加载内置权重 | 加载自己的权重，或从已有参数开始训练 |
| `--device` | 全部 | `auto` | 对照 CPU 结果时指定 `cpu`，也可指定 `cuda` 或 `mps` |
| `--data`、`--download` | 训练、评估、预测 | 使用 `MNIST/data`，不主动下载 | 本地数据缺失或另存时 |
| `--epochs`、`--lr` | 训练、微调 | 5 轮，训练学习率 0.01，微调 0.001 | 对照实验一次只改一项 |
| `--seed` | 训练、微调 | 42 | 对训练集重新划分或检查重复实验的波动 |
| `--batch-size` | 训练、评估、微调 | 训练和评估 64，微调 12 | 内存不足时减小 |
| `--limit` | 训练、评估、微调 | 使用全部数据 | 只验证流程时限制每个划分的图片数 |
| `--out` | 训练、评估、微调 | 在 `runs/` 下创建带时间戳的目录 | 固定实验名，目录必须尚不存在 |
| `--camera`、`--mode` | 摄像头 | 设备 0，`recognize` | `preview` 看原画面，`capture` 按数字键保存样本 |

### 照片、采样图和样本目录

| 参数 | 内容 | 处理方式 |
| --- | --- | --- |
| `predict --image digit.png` | 普通照片或截图 | 转灰度、判断背景、裁边、等比缩放、重心居中 |
| `predict --sample captures/7/a.png` | 采样器输出的单张图片 | 保留构图，读取为 28×28 黑底亮字 |
| `evaluate --samples captures/holdout` | 已按数字整理的整个目录 | 父目录名是真实标签，输出混淆矩阵和准确率 |

`predict` 的 `--index`、`--image` 和 `--sample` 三选一，全部省略时使用官方测试集下标 0。`--samples` 在 `camera --mode capture` 中指定写入目录，在 `finetune` 中指定训练数据，在 `evaluate` 中指定被评估的数据。

相机默认把图片存进 `captures/`，而 `finetune` 默认读 `MNIST/MNIST_Pro_digits/`。如果刚拍的照片没有参加微调，先核对两条命令的 `--samples` 是否指向同一处。

```bash
python -m MNIST camera --mode capture --samples captures/train
python -m MNIST finetune --samples captures/train --out runs/personal
python -m MNIST draw --weights runs/personal/last.pth
```

## 调试单张预测

用 `python -m MNIST predict --index 18` 调试时，沿下面四处查看一张图的形状变化。

1. `cli.py → classify` 取出图片和真实标签。此时 `image.shape` 为 `[28, 28]`，灰度值是 0–255 的整数。
2. `engine.py → predict` 增加 batch 维，再进入 `data.py → inputs` 增加通道维并归一化。现在是 `[1, 1, 28, 28]`。
3. `models.py → CNN.forward` 返回 `[1, 10]` 的原始分数。此处不要添加 softmax，训练时的交叉熵需要原始分数。
4. `engine.py → predict` 取出第一行并调用 softmax，返回长度为 10 的概率向量。`classify` 用 `topk(3)` 同时取得分数和类别编号。

换成自己的照片时，第一个断点放在 `prepare_digit`，换成采样图则看 `read_sample`。如果 28×28 的小图里只剩一道纸边，先查裁剪和光照。

## 核对评估用的权重

这里用 MLP 训练一轮，保存后再读回来。两条命令都要指定 `--model mlp`，否则默认会建一个 CNN。

```bash
python -m MNIST train --model mlp --epochs 1 --limit 256 --out runs/check-train
python -m MNIST evaluate --model mlp --weights runs/check-train/best.pth --limit 100 --out runs/check-eval
```

在 `runs/check-eval/config.json` 里查 `model` 和 `weights`，应分别是 `mlp` 和 `runs/check-train/best.pth`。再打开同目录的 `metrics.json`，这次的 `count` 应为 100，`accuracy` 等于 `correct / count`。要跑完整数据，去掉两处 `--limit`，换一组输出路径。

## 源码位置

| 文件 | 负责的内容 | 修改后要检查 |
| --- | --- | --- |
| [models.py](../MNIST/digits/models.py) | MLP、CNN、内置权重表和加载 | 原权重能否严格加载，输出是否为 `[B, 10]` |
| [data.py](../MNIST/digits/data.py) | 数据划分、按批归一化、自采标签和裁剪 | 不同背景、空白输入、只含部分类别的数据 |
| [engine.py](../MNIST/digits/engine.py) | 训练、评估和单图预测 | 最后一批较小时的平均损失，混淆矩阵的行列顺序 |
| [cli.py](../MNIST/digits/cli.py) | 命令参数、设备、训练和输出目录 | `--help`、默认值、输出文件及旧入口 |
| [live.py](../MNIST/digits/live.py) | 鼠标手写板、摄像头和采样 | 空白帧不预测，退出时释放设备，保存的图不含提示框 |
| [plots.py](../MNIST/digits/plots.py) | 无窗口绘图 | 即使没有错例也能导出报告 |

`pro` 和 `cnn` 的层名、参数形状相同，可以互换权重。改网络时如果还想读老文件，保留原类，另写一个新类。`build_model` 用 `weights_only=True` 把参数字典读到 CPU 上，再严格匹配每一层。只加载来源可信的文件。

## 旧文件名对照

在根目录执行 `python MNIST/文件名.py`，或进入 `MNIST/` 直接运行脚本。脚本里的 `if __package__` 用来区分两种导入方式。按文件名运行时从同级目录导入 `digits`，按模块运行时用包内相对导入。

除单批次练习外，下表第二列的命令都可以接在 `python -m MNIST` 后面。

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

从旧参数继续训练时，加 `--weights MNIST/CNN_MNIST_model.pth`。程序会新建优化器，上一轮的动量不会带过来。内置文件和默认输出目录按仓库位置查找，手动传入的相对路径从当前工作目录算起。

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

测试直接使用本地数据和权重。没装 OpenCV 时会跳过交互测试。装好 `requirements-camera.txt` 后，测试用合成画面和模拟鼠标事件检查采集、识别和设备释放。相机权限、画面清晰度和窗口响应还得在本机检查。

`runs/`、`captures/` 和 `.venv/` 默认不进 Git。采样时按一次数字键保存一张处理后的灰度图。分享实验前，记得检查图片内容和 `config.json` 里的本地路径。
