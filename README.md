# MNIST 手写数字识别

用 PyTorch 写的两个分类器，一个是两层的 MLP，另一个是有两层卷积的 CNN。两者都识别 28×28 的灰度图，一次只认一个数字。仓库里有 MNIST 原始数据、训练好的权重和 63 张摄像头采集的样本。

![测试集下标 18 的手写数字。MLP 认成了 3，CNN 认成了 8](docs/prediction-18.png)

这张 3 在测试集里的下标是 18。CNN 把它认成了 8，结构简单得多的 MLP 反倒认对了。把整套测试集翻一遍，这样的图还有 37 张。

[中文教材](docs/textbook.md) · [教材 PDF](docs/textbook.pdf) · [训练教程](docs/tutorial.md) · [实验 Notebook](MNIST实验课.ipynb) · [参数和常见报错](docs/maintenance.md)

## 安装

下列命令在 Python 3.12 下测试过。下载了 ZIP 的话，解压后进入能看到 `README.md` 和 `MNIST/` 的目录，跳过前两行。

```bash
git clone https://github.com/RandiMingQiu/MNIST-CNN.git
cd MNIST-CNN
python -m venv .venv
```

按终端类型激活虚拟环境。

| 终端 | 命令 |
| --- | --- |
| Windows PowerShell | `.\.venv\Scripts\Activate.ps1` |
| Windows CMD | `.venv\Scripts\activate.bat` |
| macOS / Linux | `source .venv/bin/activate` |

Windows 和 Linux 上如果只用 CPU，可以先装体积较小的 [PyTorch CPU 版](https://pytorch.org/get-started/previous-versions/)。macOS 跳过这一步。

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
```

装好依赖后就可以离线运行。下面两条预测命令用的是页首那张图。

```bash
python -m pip install -r requirements.txt
python -m MNIST predict --index 18 --model mlp
python -m MNIST predict --index 18 --model cnn
```

## 三份权重

| `--model` | `MNIST/` 下的权重文件 | MNIST 测试集 | 自采图片 |
| --- | --- | ---: | ---: |
| `mlp` | `Mnist_model.pth` | 97.88% | 7 / 63 |
| `cnn`（默认） | `CNN_MNIST_model.pth` | 98.99% | 19 / 63 |
| `pro` | `CNN_MNIST_modelpro.pth` | 95.59% | 61 / 63 |

`pro` 用的是同一个 CNN，换了微调后的参数。右栏的 63 张图可能参与过微调，而且各类数量差得不少，数字 6 有 11 张，8 只有 2 张。要看换个人写还能认对多少，得另外采一组，做法见[教程第 6 节](docs/tutorial.md#personal)。

运行 `python -m MNIST evaluate` 可以复现默认 CNN 在 10,000 张测试图上的结果。左图按行读，数字 4 那一行、9 那一列的 7，表示有 7 张 4 被认成了 9。

![CNN 答对 9,899 张，右侧是按测试集顺序取出的前 12 张错例](docs/cnn-evaluation.png)

## 训练和评估

```bash
python MNIST/代码默写.py
python -m MNIST train --model mlp --epochs 1 --limit 256
python -m MNIST train --model cnn --epochs 5 --seed 42 --out runs/my-cnn
python -m MNIST evaluate --weights runs/my-cnn/best.pth
```

第一行只更新一次参数，打印输出层的变化。第二行用少量数据试跑。后两行连起来用，先训练 CNN，再评估验证损失最低的那一轮。

`--out` 需要一个尚不存在的目录。省略它，程序会在 `runs/` 下按时间新建目录。**训练完再运行 `predict` 或 `evaluate`，记得带上 `--weights`**，否则程序仍然读上表里的文件。其他参数见 `python -m MNIST train --help`。

## 识别自己的字

普通照片用 `--image`，画面里只留一个数字。采样脚本存下来的黑底小图用 `--sample`，这样不会再裁一次边。

```bash
python -m MNIST predict --image digit.png
python -m MNIST predict --model pro --sample MNIST/MNIST_Pro_digits/0/1770540804923.png
```

手写板和摄像头需要图形桌面和 OpenCV。

```bash
python -m pip install -r requirements-camera.txt
python -m MNIST draw
python -m MNIST camera
```

手写板里按住鼠标左键写字，按 `c` 清空。按 `q` 或 Esc 退出后再启动摄像头。把白纸上的黑字放在绿框里，右上角的小图就是模型收到的笔迹。外接摄像头可以试 `--camera 1`。

用仓库里的 63 张图试一次微调，可以运行 `python -m MNIST finetune --epochs 1`。默认从普通 CNN 开始，结果另存为 `last.pth`。要换成自己的笔迹，加上 `--samples captures/train`，每个数字的图片放在对应的子目录里，例如 `captures/train/7/a.png`。

## 读代码

[models.py](MNIST/digits/models.py) 里的 `CNN.forward` 只有几行。读到 `fc1` 时，可以往前推一遍 500 个输入是怎么算出来的。[实验课第 4 节](MNIST实验课.ipynb) 有每一步的特征图。训练循环在 [engine.py](MNIST/digits/engine.py)，图片预处理在 [data.py](MNIST/digits/data.py)。

GitHub 能直接预览实验课的输出。要自己改参数，在虚拟环境里运行 `python -m pip install ipykernel`，用 VS Code 的 Jupyter 扩展打开 `MNIST实验课.ipynb`，内核选 `.venv`。

作者　RandiMingQiu
