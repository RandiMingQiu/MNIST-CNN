# MNIST 手写数字识别 · 从第一张图到自己的笔迹

用 PyTorch 训练 MLP 和 CNN，再把模型接到图片、鼠标手写板和摄像头上。仓库附带 MNIST 数据、三份权重和 63 张自采数字。安装依赖后，第一次预测就可以离线运行。

## 项目教材 · 用 PyTorch 学手写数字识别

**[在线阅读 12 章教材](docs/textbook.md) · [下载教材 PDF](docs/textbook.pdf) · [打开配套实验课](MNIST实验课.ipynb)**

从一张被认错的手写 3 开始，逐步手算线性层、交叉熵、梯度和卷积，再用 PyTorch 检验。第 8 章给出三档学习率、三个随机种子的对照实验。每章末尾都有自测题，附录提供完整解答。

## 从哪里开始学

| 你现在想解决的问题 | 建议从这里开始 | 做完后可以验证 |
| --- | --- | --- |
| 第一次接触 PyTorch，怎么跑起来？ | 先跟着本页安装并预测，再读 [中文教程](docs/tutorial.md) 第 1 至 3 节 | 写出第一个 MLP，解释为什么输出有 10 列 |
| 为什么同一张 3 会得到两种答案？ | 打开 [配图实验课 Notebook](MNIST实验课.ipynb) | 逐层观察卷积和池化，手算交叉熵，比较权重更新前后 |
| 怎样独立训练和评估？ | 读 [中文教程](docs/tutorial.md) 第 4 至 6 节 | 选出最佳权重，查出最容易漏认的数字，验证自己的新笔迹 |
| 怎么读源码、改配置、定位报错？ | 查看 [运行与维护手册](docs/maintenance.md) | 找到对应函数，从输入到输出逐步排查 |

**不用装 Jupyter 也可以学。** GitHub 可以直接预览 Notebook 里的实测输出。想修改代码，在装好下方基础依赖后执行 `python -m pip install ipykernel`，在 VS Code 中用 Jupyter 扩展打开 `MNIST实验课.ipynb`，内核选择本项目的 `.venv`。只看中文教程也能完成训练。

## 先看一次真实预测

推荐 Python 3.12。如果下载的是项目压缩包，先解压，再用终端进入同时含有 `README.md` 和 `MNIST/` 的文件夹，从第三行开始。用 Git 获取项目时，从第一行开始。

```bash
git clone https://github.com/RandiMingQiu/MNIST-CNN.git
cd MNIST-CNN
python -m venv .venv
```

激活虚拟环境，选择适合自己终端的一行。

| 终端 | 命令 |
| --- | --- |
| Windows PowerShell | `.\.venv\Scripts\Activate.ps1` |
| Windows CMD | `.venv\Scripts\activate.bat` |
| macOS / Linux | `source .venv/bin/activate` |

只使用 CPU 的 Linux / Windows 用户可以先装 [PyTorch 官方 CPU 版](https://pytorch.org/get-started/previous-versions/)，节省下载空间。macOS 用户直接执行下一组命令。

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
```

安装基础依赖，识别测试集第 0 张图。

```bash
python -m pip install -r requirements.txt
python -m MNIST predict --index 0
```

仓库内置的 CNN 会给出以下结果，分数按百分比四舍五入。

```text
真实标签：7
预测结果：7
前三名：7 (100.00%)  3 (0.00%)  9 (0.00%)
```

接着把下标改成 18。两条命令读取同一张图，却给出不同答案。

```bash
python -m MNIST predict --index 18 --model mlp
python -m MNIST predict --index 18 --model cnn
```

![手写的 3，MLP 选 3，CNN 选 8](docs/prediction-18.png)

先自己判断这像几，再看柱状图。绿色是标签 3 的分数，橙色是 CNN 选中的 8。要知道这些分数从哪里来，可以跟着 [实验课](MNIST实验课.ipynb) 逐格观察。

想看完整测试结果？运行 `python -m MNIST evaluate`。下面这张图来自内置 CNN 的完整评估。左侧每一行代表真实数字，右侧标出前 12 张错例的真实值和预测值。

![CNN 测试报告。正确 9899 张，错 101 张。数字 4 被读成 9 共 7 次。](docs/cnn-evaluation.png)

## 选一条路线

| 我想做什么 | 在项目根目录执行 |
| --- | --- |
| 看一批数据如何更新权重 | `python MNIST/代码默写.py` |
| 试自己的照片，画面内只留一个数字 | `python -m MNIST predict --image digit.png` |
| 试仓库内已经处理好的黑底样本 | `python -m MNIST predict --model pro --sample MNIST/MNIST_Pro_digits/0/1770540804923.png` |
| 用少量数据检查训练流程 | `python -m MNIST train --model mlp --epochs 1 --limit 256` |
| 训练完整 CNN | `python -m MNIST train --epochs 5 --seed 42 --out runs/my-cnn` |
| 评估刚训练的权重 | `python -m MNIST evaluate --weights runs/my-cnn/best.pth` |
| 用仓库内的 63 张样本微调 CNN | `python -m MNIST finetune --epochs 1` |
| 看全部参数 | `python -m MNIST --help` 或 `python -m MNIST train --help` |

每次训练和评估都会打印输出目录。默认在 `runs/` 下新建目录。指定 `--out` 时请用新名字，避免覆盖已有实验。`predict` 和 `evaluate` 默认加载仓库权重，使用新模型时请明确传入 `--weights`。

## 用自己的手写数字试试

桌面交互另需 OpenCV。鼠标手写板无需摄像头。

```bash
python -m pip install -r requirements-camera.txt
python -m MNIST draw
```

按住鼠标左键在黑色区域写一个数字，右侧实时显示前三名。按 `c` 清空，`q` 或 Esc 退出。要识别纸上的数字，运行 `python -m MNIST camera`，把白纸上的黑字放入绿色方框。外接摄像头可以试 `--camera 1`。

## 哪份权重更合适？

用同一套评估代码在 CPU 上实测。三份历史权重都保留在 `MNIST/` 下。

| `--model` | 权重 | 官方测试集（10,000 张） | 自采样本回放（63 张） |
| --- | --- | ---: | ---: |
| `mlp` | `Mnist_model.pth` | 97.88% | 7 / 63 |
| **`cnn`（默认）** | `CNN_MNIST_model.pth` | **98.99%** | 19 / 63 |
| `pro` | `CNN_MNIST_modelpro.pth` | 95.59% | **61 / 63** |

普通 CNN 在标准测试集上表现最好。微调版更适应这批带有边框和光照干扰的自采图片。**这些图片可能已用于微调**，回放结果不能估计新笔迹的准确率。教程最后一节会带你用两次独立采集做对照。

[继续学习：逐层追踪张量、训练、读错例和微调](docs/tutorial.md) · [排错、旧脚本对照和测试](docs/maintenance.md)

作者 · RandiMingQiu
