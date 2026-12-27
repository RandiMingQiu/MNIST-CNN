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


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("请输入正整数")
    return number


def parser():
    cli = argparse.ArgumentParser(prog="python -m MNIST", description="MNIST 手写数字实验室")
    commands = cli.add_subparsers(dest="command", required=True)
    for cmd, description in {
        "train": "用 MNIST 从头训练或载入权重继续学习",
        "finetune": "使用分目录采集的数字微调 CNN",
        "evaluate": "测试集评估，输出混淆矩阵和错例",
        "predict": "识别单张图片或指定编号的测试样本",
        "draw": "鼠标手写板",
        "camera": "摄像头预览、采集或识别",
    }.items():
        p = commands.add_parser(cmd, help=description, description=description)
        choices = {"train": ["cnn", "mlp"], "finetune": ["cnn", "pro"]}
        p.add_argument("--model", choices=choices.get(cmd, list(WEIGHTS)), default="cnn")
        p.add_argument("--weights", type=Path, help="指定 .pth 权重，覆盖模型预设")
        p.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
        if cmd in ("train", "evaluate", "predict"):
            p.add_argument("--data", type=Path, default=ROOT / "data", help="MNIST 数据根目录")
            p.add_argument("--download", action="store_true", help="允许下载缺失的数据集")
        if cmd in ("train", "evaluate", "finetune"):
            p.add_argument("--out", type=Path, help="本次实验的新目录，默认 runs/时间戳")
            p.add_argument("--batch-size", type=positive, default=12 if cmd == "finetune" else 64)
            p.add_argument("--limit", type=positive, help="每个数据划分最多取多少张，供快速检查")
        if cmd in ("train", "finetune"):
            p.add_argument("--epochs", type=positive, default=5)
            p.add_argument("--lr", type=float, default=0.001 if cmd == "finetune" else 0.01)
            p.add_argument("--seed", type=int, default=42)
        if cmd in ("finetune", "evaluate"):
            p.add_argument(
                "--samples",
                type=Path,
                default=ROOT / "MNIST_Pro_digits" if cmd == "finetune" else None,
                help="自采 PNG 根目录，子目录名为数字",
            )
        if cmd == "predict":
            source = p.add_mutually_exclusive_group()
            source.add_argument("--image", type=Path, help="单个数字的照片或截图")
            source.add_argument("--sample", type=Path, help="已预处理的黑底亮字样本")
            source.add_argument("--index", type=int, default=0, help="测试集下标，默认 0")
        if cmd == "camera":
            p.add_argument(
                "--mode", choices=["preview", "capture", "recognize"], default="recognize"
            )
            p.add_argument("--camera", type=int, default=0, help="摄像头编号")
            p.add_argument("--samples", type=Path, default=ROOT.parent / "captures")
    return cli


def select_device(request):
    available = {
        "cpu": True,
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
    }
    if request == "auto":
        return next(d for d in ("cuda", "mps", "cpu") if available[d])
    if not available[request]:
        raise ValueError(f"设备 {request} 不可用，请试试 --device cpu")
    return request


def write_json(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )


def run_dir(args):
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    path = args.out or ROOT.parent / "runs" / f"{args.command}-{args.model}-{stamp}"
    # 绝不悄悄覆盖上一次实验或仓库附带的权重。
    path.mkdir(parents=True, exist_ok=False)
    write_json(path / "config.json", {**vars(args), "torch": torch.__version__})
    print(f"输出目录：{path}", flush=True)
    return path


def batches(dataset, args, shuffle=False):
    if args.limit:
        dataset = Subset(dataset, range(min(len(dataset), args.limit)))
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle)


def fit(args, model):
    from .plots import plot_history

    validation = None
    if args.command == "train":
        train, val = split_train(mnist(args.data, True, args.download), args.seed)
        validation = batches(val, args)
    else:
        train = samples(args.samples)
    loader = batches(train, args, shuffle=True)
    out = run_dir(args)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)
    best_loss = math.inf
    history = []
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, loader, optimizer, args.model, args.device)
        row = {"epoch": epoch, "train_loss": loss}
        message = f"Epoch {epoch}/{args.epochs} | train_loss={loss:.4f}"
        if not math.isfinite(loss):
            raise ValueError("训练损失异常，请降低学习率或检查输入数据")
        if validation is not None:
            val = evaluate(model, validation, args.model, args.device)
            if not math.isfinite(val.loss):
                raise ValueError("验证损失异常，请降低学习率或检查输入数据")
            row.update(val_loss=val.loss, val_accuracy=val.accuracy)
            message += f" | val_loss={val.loss:.4f} | val_accuracy={val.accuracy:.2%}"
            if val.loss < best_loss:
                best_loss = val.loss
                torch.save(model.state_dict(), out / "best.pth")
        history.append(row)
        torch.save(model.state_dict(), out / "last.pth")
        write_json(out / "history.json", history)
        print(message, flush=True)
    plot_history(history, out / "loss.png")


def test_model(args, model):
    from .plots import plot_evaluation

    dataset = samples(args.samples) if args.samples else mnist(args.data, False, args.download)
    loader = batches(dataset, args)
    result = evaluate(model, loader, args.model, args.device, max_errors=12)
    out = run_dir(args)
    summary = result.summary()
    write_json(out / "metrics.json", summary)
    plot_evaluation(result, args.model, out / "evaluation.png", custom=bool(args.samples))
    print(
        f"正确率：{result.accuracy:.2%} ({summary['correct']}/{summary['count']}) | loss={result.loss:.4f}"
    )


def classify(args, model):
    if args.image:
        with Image.open(args.image) as source:
            image = prepare_digit(source)
    elif args.sample:
        image = read_sample(args.sample)
    else:
        test = mnist(args.data, False, args.download)
        if not 0 <= args.index < len(test):
            raise ValueError(f"--index 范围为 0 到 {len(test) - 1}")
        image, label = test[args.index]
        print(f"真实标签：{label.item()}")
    scores, digits = predict(model, image, args.model, args.device).topk(3)
    print(f"预测结果：{digits[0].item()}")
    print(
        "前三名："
        + "  ".join(f"{d.item()} ({s.item():.2%})" for d, s in zip(digits, scores, strict=True))
    )


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    try:
        if hasattr(args, "lr"):
            if not 0 <= args.seed < 2**63:
                raise ValueError("--seed 应为 0 至 2^63-1 的整数")
            if not math.isfinite(args.lr) or args.lr <= 0:
                raise ValueError("--lr 必须是有限正数")
            torch.manual_seed(args.seed)
        if args.command == "train" and args.weights:
            print("已指定初始权重。请确保它未使用本次验证集，避免验证分数偏高。")
        args.device = select_device(args.device)
        if args.command == "camera" and args.mode != "recognize":
            from .live import camera

            return camera(args, None)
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
    except FileExistsError as exc:
        cli.error(f"输出目录已存在：{exc.filename}，请指定新的 --out")
    except (OSError, RuntimeError, ValueError, pickle.UnpicklingError, EOFError) as exc:
        cli.error(str(exc))
