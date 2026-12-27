# 运行与维护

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

- **找不到 MNIST 模块**　切换到含 `README.md` 和 `MNIST/` 的根目录，检查 `python -m pip --version` 指向当前虚拟环境。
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
