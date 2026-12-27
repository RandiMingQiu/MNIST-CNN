"""运行 python -m MNIST --help 查看所有命令。"""

import argparse
import json
import math
import pickle
from datetime import datetime
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset

from .data import mnist, prepare_digit, read_sample, samples, split_train
from .engine import evaluate, predict, train_epoch
from .models import ROOT, WEIGHTS, build_model


# 轮数、批大小和样本上限共用这个检查。
def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("请输入正整数")
    return number


def parser():
    cli = argparse.ArgumentParser(prog="python -m MNIST", description="MNIST 手写数字识别")
    # main 按 args.command 分派任务，旧脚本也走这里。
    commands = cli.add_subparsers(dest="command", required=True)
    for cmd, description in {
        "train": "在 MNIST 上训练 MLP 或 CNN",
        "finetune": "用按数字分目录存放的图片微调 CNN",
        "evaluate": "评估模型并保存混淆矩阵和错例",
        "predict": "识别单张图片或指定编号的测试样本",
        "draw": "鼠标手写板",
        "camera": "摄像头预览、采集或识别",
    }.items():
        p = commands.add_parser(cmd, help=description, description=description)
        # pro 和 cnn 只差一份权重，从头训练时用 cnn 即可。
        choices = {"train": ["cnn", "mlp"], "finetune": ["cnn", "pro"]}
        p.add_argument("--model", choices=choices.get(cmd, list(WEIGHTS)), default="cnn")
        p.add_argument("--weights", type=Path, help="指定 .pth 权重，覆盖模型预设")
        p.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
        # 默认读本地数据。只有带 --download 才尝试补齐缺失的文件。
        if cmd in ("train", "evaluate", "predict"):
            p.add_argument("--data", type=Path, default=ROOT / "data", help="MNIST 数据根目录")
            p.add_argument("--download", action="store_true", help="允许下载缺失的数据集")
        if cmd in ("train", "evaluate", "finetune"):
            p.add_argument("--out", type=Path, help="本次实验的新目录，默认 runs/时间戳")
            p.add_argument("--batch-size", type=positive, default=12 if cmd == "finetune" else 64)
            p.add_argument("--limit", type=positive, help="每个数据划分最多取多少张，供快速检查")
        # 微调样本少，默认学习率取从头训练的十分之一。
        if cmd in ("train", "finetune"):
            p.add_argument("--epochs", type=positive, default=5)
            p.add_argument("--lr", type=float, default=0.001 if cmd == "finetune" else 0.01)
            p.add_argument("--seed", type=int, default=42)
        # evaluate 用 None 表示官方测试集。finetune 默认读仓库里的自采图。
        if cmd in ("finetune", "evaluate"):
            p.add_argument(
                "--samples",
                type=Path,
                default=ROOT / "MNIST_Pro_digits" if cmd == "finetune" else None,
                help="自采 PNG 根目录，子目录名为数字",
            )
        if cmd == "predict":
            # 普通照片和采样器存的小图处理方法不同，一次只能选一个来源。
            source = p.add_mutually_exclusive_group()
            source.add_argument("--image", type=Path, help="单个数字的照片或截图")
            source.add_argument("--sample", type=Path, help="已预处理的黑底亮字样本")
            source.add_argument("--index", type=int, default=0, help="测试集下标，默认 0")
        if cmd == "camera":
            p.add_argument(
                "--mode", choices=["preview", "capture", "recognize"], default="recognize"
            )
            p.add_argument("--camera", type=int, default=0, help="摄像头编号")
            # 采集目录与默认微调目录不同。微调新图时要给 finetune 传同一个 --samples。
            p.add_argument("--samples", type=Path, default=ROOT.parent / "captures")
    return cli


def select_device(request):
    # CUDA 和 Apple 的 MPS 都要检查当前机器能否实际使用。
    available = {
        "cpu": True,
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
    }
    # 只在 auto 模式下回退到 CPU，指定设备不可用时直接报错。
    if request == "auto":
        return next(d for d in ("cuda", "mps", "cpu") if available[d])
    if not available[request]:
        raise ValueError(f"设备 {request} 不可用，请试试 --device cpu")
    return request


def write_json(path, obj):
    # default=str 把配置里的 Path 写成路径字符串，指标仍按数值保存。
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )


def run_dir(args):
    # 默认写在仓库的 runs/ 下。手动给的相对路径则从当前工作目录算起。
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    path = args.out or ROOT.parent / "runs" / f"{args.command}-{args.model}-{stamp}"
    # 目录重名就报错，以免覆盖上次训练的权重。
    path.mkdir(parents=True, exist_ok=False)
    # 这里的 device 和 weights 已经由 main 解析过，方便核对实际用的设备和初始权重。
    write_json(path / "config.json", {**vars(args), "torch": torch.__version__})
    print(f"输出目录：{path}", flush=True)
    return path


def batches(dataset, args, shuffle=False):
    # 先截取前 N 张再打乱。自采图按类别排序，截取后可能只剩一类。
    if args.limit:
        dataset = Subset(dataset, range(min(len(dataset), args.limit)))
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle)


# 常规训练从 MNIST 划出验证集。微调用自采图，验证样本需要另留。
def fit(args, model):
    # 单图识别用不到 Matplotlib，画曲线时再导入。
    from .plots import plot_history

    validation = None
    if args.command == "train":
        # 只拆分官方训练集，测试图留到选好权重后再用。
        train, val = split_train(mnist(args.data, True, args.download), args.seed)
        validation = batches(val, args)
    else:
        # 自采目录里有多少张就用多少张，除非指定了 --limit。
        train = samples(args.samples)
    loader = batches(train, args, shuffle=True)
    out = run_dir(args)
    # 优化器建在循环外，动量才能带到下一轮。--weights 只加载参数，不恢复动量。
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)
    # 第一轮只要验证损失有限，就会写出 best.pth。
    best_loss = math.inf
    history = []
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, loader, optimizer, args.model, args.device)
        row = {"epoch": epoch, "train_loss": loss}
        message = f"Epoch {epoch}/{args.epochs} | train_loss={loss:.4f}"
        # 遇到 NaN 或无穷大，保留上一轮的文件。
        if not math.isfinite(loss):
            raise ValueError("训练损失异常，请降低学习率或检查输入数据")
        if validation is not None:
            val = evaluate(model, validation, args.model, args.device)
            if not math.isfinite(val.loss):
                raise ValueError("验证损失异常，请降低学习率或检查输入数据")
            row.update(val_loss=val.loss, val_accuracy=val.accuracy)
            message += f" | val_loss={val.loss:.4f} | val_accuracy={val.accuracy:.2%}"
            # 按原值比较。即使终端显示的四位小数相同，也可能要换掉 best.pth。
            if val.loss < best_loss:
                best_loss = val.loss
                torch.save(model.state_dict(), out / "best.pth")
        # last.pth 每轮更新。微调没有验证集，只写这一份权重。
        history.append(row)
        torch.save(model.state_dict(), out / "last.pth")
        write_json(out / "history.json", history)
        print(message, flush=True)
    plot_history(history, out / "loss.png")


def test_model(args, model):
    from .plots import plot_evaluation

    # 传了 --samples 时，标签取自 PNG 的父目录名。
    dataset = samples(args.samples) if args.samples else mnist(args.data, False, args.download)
    loader = batches(dataset, args)
    # 图上有 3 × 4 个位置，只留前 12 张错图。准确率仍按全部样本算。
    result = evaluate(model, loader, args.model, args.device, max_errors=12)
    out = run_dir(args)
    summary = result.summary()
    write_json(out / "metrics.json", summary)
    plot_evaluation(result, args.model, out / "evaluation.png", custom=bool(args.samples))
    print(
        f"正确率：{result.accuracy:.2%} ({summary['correct']}/{summary['count']}) | loss={result.loss:.4f}"
    )


def classify(args, model):
    # --sample 读的是已经裁好的图，不能再按普通照片裁第二次。
    if args.image:
        with Image.open(args.image) as source:
            image = prepare_digit(source)
    elif args.sample:
        image = read_sample(args.sample)
    else:
        test = mnist(args.data, False, args.download)
        # 测试集编号从 0 开始，拒绝会被 Python 当作倒数第一张的 -1。
        if not 0 <= args.index < len(test):
            raise ValueError(f"--index 范围为 0 到 {len(test) - 1}")
        image, label = test[args.index]
        print(f"真实标签：{label.item()}")
    # 例如选中 8 时，digits[0] 是 8，scores[0] 才是它的概率。
    scores, digits = predict(model, image, args.model, args.device).topk(3)
    print(f"预测结果：{digits[0].item()}")
    print(
        "前三名："
        + "  ".join(f"{d.item()} ({s.item():.2%})" for d, s in zip(digits, scores, strict=True))
    )


def main(argv=None):
    # 旧脚本和测试直接传参数列表。命令行运行时由 argparse 读取 sys.argv。
    cli = parser()
    args = cli.parse_args(argv)
    try:
        # train 和 finetune 才有 lr 和 seed。种子要在模型初始化前设置。
        if hasattr(args, "lr"):
            if not 0 <= args.seed < 2**63:
                raise ValueError("--seed 应为 0 至 2^63-1 的整数")
            if not math.isfinite(args.lr) or args.lr <= 0:
                raise ValueError("--lr 必须是有限正数")
            torch.manual_seed(args.seed)
        # 即使重新划分，旧权重也可能在训练时见过这批验证图。
        if args.command == "train" and args.weights:
            print("已指定初始权重。请确保它未使用本次验证集，避免验证分数偏高。")
        args.device = select_device(args.device)
        # 相机预览和采样不依赖权重文件。
        if args.command == "camera" and args.mode != "recognize":
            from .live import camera

            return camera(args, None)
        # 只有 train 默认随机初始化。其余需要模型的命令都先查内置权重表。
        if args.command != "train" and args.weights is None:
            args.weights = WEIGHTS[args.model]
        model = build_model(args.model, args.weights).to(args.device)
        if args.command in ("train", "finetune"):
            fit(args, model)
        elif args.command == "evaluate":
            test_model(args, model)
        elif args.command == "predict":
            classify(args, model)
        else:
            from .live import camera, draw

            (camera if args.command == "camera" else draw)(args, model)
    # argparse 会打印出错原因，并以非零状态退出。
    except FileExistsError as exc:
        cli.error(f"输出目录已存在：{exc.filename}，请指定新的 --out")
    except (OSError, RuntimeError, ValueError, pickle.UnpicklingError, EOFError) as exc:
        cli.error(str(exc))
