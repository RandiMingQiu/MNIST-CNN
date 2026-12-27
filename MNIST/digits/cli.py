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


# 作为 argparse 的 type 回调复用，提前拦截 0 和负数，避免创建空训练循环或无效批次。
def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("请输入正整数")
    return number


def parser():
    cli = argparse.ArgumentParser(prog="python -m MNIST", description="MNIST 手写数字实验室")
    # 子命令名保存在 args.command 中。这里统一注册，main 负责分派，旧文件名也走同一个解析器。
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
        # pro 与 cnn 结构相同，区别在于加载的权重。因此从零训练只需要 mlp 和 cnn 两种选择。
        choices = {"train": ["cnn", "mlp"], "finetune": ["cnn", "pro"]}
        p.add_argument("--model", choices=choices.get(cmd, list(WEIGHTS)), default="cnn")
        p.add_argument("--weights", type=Path, help="指定 .pth 权重，覆盖模型预设")
        p.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
        # 只有需要官方数据的任务才暴露 --data。默认用仓库里的文件，显式指定 --download 才允许补下载。
        if cmd in ("train", "evaluate", "predict"):
            p.add_argument("--data", type=Path, default=ROOT / "data", help="MNIST 数据根目录")
            p.add_argument("--download", action="store_true", help="允许下载缺失的数据集")
        if cmd in ("train", "evaluate", "finetune"):
            p.add_argument("--out", type=Path, help="本次实验的新目录，默认 runs/时间戳")
            p.add_argument("--batch-size", type=positive, default=12 if cmd == "finetune" else 64)
            p.add_argument("--limit", type=positive, help="每个数据划分最多取多少张，供快速检查")
        # 微调以已经学过的权重为起点，使用较小的学习率，减少少量新样本对已有特征的扰动。
        if cmd in ("train", "finetune"):
            p.add_argument("--epochs", type=positive, default=5)
            p.add_argument("--lr", type=float, default=0.001 if cmd == "finetune" else 0.01)
            p.add_argument("--seed", type=int, default=42)
        # 微调默认读取仓库自采图。评估默认保留 None，以便区分官方测试集和显式指定的自采目录。
        if cmd in ("finetune", "evaluate"):
            p.add_argument(
                "--samples",
                type=Path,
                default=ROOT / "MNIST_Pro_digits" if cmd == "finetune" else None,
                help="自采 PNG 根目录，子目录名为数字",
            )
        if cmd == "predict":
            # 这三种来源的预处理约定不同。互斥参数避免同时提供图片和下标时悄悄忽略其中一个。
            source = p.add_mutually_exclusive_group()
            source.add_argument("--image", type=Path, help="单个数字的照片或截图")
            source.add_argument("--sample", type=Path, help="已预处理的黑底亮字样本")
            source.add_argument("--index", type=int, default=0, help="测试集下标，默认 0")
        if cmd == "camera":
            p.add_argument(
                "--mode", choices=["preview", "capture", "recognize"], default="recognize"
            )
            p.add_argument("--camera", type=int, default=0, help="摄像头编号")
            # 这里只指定采集写入位置。用新照片微调时还要把该目录传给 finetune --samples。
            p.add_argument("--samples", type=Path, default=ROOT.parent / "captures")
    return cli


def select_device(request):
    # 按运行时实际可用性判断后端。CUDA 对应受支持的 NVIDIA GPU，MPS 对应 Apple 的 Metal 后端。
    available = {
        "cpu": True,
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
    }
    # 仅自动模式允许回退到 CPU。用户指定设备时，报错比悄悄切换更有利于复现实验。
    if request == "auto":
        return next(d for d in ("cuda", "mps", "cpu") if available[d])
    if not available[request]:
        raise ValueError(f"设备 {request} 不可用，请试试 --device cpu")
    return request


def write_json(path, obj):
    # 保留中文可读性。配置中的 Path 由 default=str 转成路径文本，指标本身仍保存为数值。
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )


def run_dir(args):
    # 默认目录名同时记录任务、模型和时间。显式传入 --out 时按当前工作目录解析。
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    path = args.out or ROOT.parent / "runs" / f"{args.command}-{args.model}-{stamp}"
    # 绝不悄悄覆盖上一次实验或仓库附带的权重。
    path.mkdir(parents=True, exist_ok=False)
    # 记录解析后的真实设备和初始权重路径，复查实验时可区分从零训练与热启动。
    write_json(path / "config.json", {**vars(args), "torch": torch.__version__})
    print(f"输出目录：{path}", flush=True)
    return path


def batches(dataset, args, shuffle=False):
    # 调试时先截取索引，再由 DataLoader 按需打乱。它取的是当前数据划分的前 N 张，不保证类别均衡。
    if args.limit:
        dataset = Subset(dataset, range(min(len(dataset), args.limit)))
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle)


# 调用链为 fit → train_epoch → evaluate。只有常规训练划出验证集，微调需另外准备独立留出样本。
def fit(args, model):
    # 按任务延迟加载绘图库，单图预测和摄像头预览无需初始化 Matplotlib。
    from .plots import plot_history

    validation = None
    if args.command == "train":
        # True 只读取官方训练图，避免把测试集用于挑选最佳轮次。验证时保留固定顺序。
        train, val = split_train(mnist(args.data, True, args.download), args.seed)
        validation = batches(val, args)
    else:
        # 自采图片可能很少且类别不全。此处用全部给定图片学习，不对同一批样本报告验证成绩。
        train = samples(args.samples)
    loader = batches(train, args, shuffle=True)
    out = run_dir(args)
    # 在轮次循环外创建优化器，使动量跨轮保留。--weights 只恢复模型参数，不恢复旧优化器状态。
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)
    # 初始上界为正无穷，保证第一次有效验证就保存一份可用的 best.pth。
    best_loss = math.inf
    history = []
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, loader, optimizer, args.model, args.device)
        row = {"epoch": epoch, "train_loss": loss}
        message = f"Epoch {epoch}/{args.epochs} | train_loss={loss:.4f}"
        # 检查 NaN 和无穷值，避免用发散后的参数覆盖上一个有效轮次的文件。
        if not math.isfinite(loss):
            raise ValueError("训练损失异常，请降低学习率或检查输入数据")
        if validation is not None:
            val = evaluate(model, validation, args.model, args.device)
            if not math.isfinite(val.loss):
                raise ValueError("验证损失异常，请降低学习率或检查输入数据")
            row.update(val_loss=val.loss, val_accuracy=val.accuracy)
            message += f" | val_loss={val.loss:.4f} | val_accuracy={val.accuracy:.2%}"
            # 按未四舍五入的验证损失选模型。两个轮次打印的损失相同，实际数值仍可能不同。
            if val.loss < best_loss:
                best_loss = val.loss
                torch.save(model.state_dict(), out / "best.pth")
        # 每轮都更新最近权重与历史记录。微调没有验证集，所以只会生成 last.pth。
        history.append(row)
        torch.save(model.state_dict(), out / "last.pth")
        write_json(out / "history.json", history)
        print(message, flush=True)
    plot_history(history, out / "loss.png")


def test_model(args, model):
    from .plots import plot_evaluation

    # --samples 指向按数字分目录的 PNG。省略时读取官方测试集，注意两者的分数不能直接互换。
    dataset = samples(args.samples) if args.samples else mnist(args.data, False, args.download)
    loader = batches(dataset, args)
    # 报告右侧是 3 行 4 列的错例区。保留前 12 个错例足够绘图，不影响整份数据的统计结果。
    result = evaluate(model, loader, args.model, args.device, max_errors=12)
    out = run_dir(args)
    # JSON 和图表共用同一个 Evaluation，保证图里显示的准确率与导出的原始计数一致。
    summary = result.summary()
    write_json(out / "metrics.json", summary)
    plot_evaluation(result, args.model, out / "evaluation.png", custom=bool(args.samples))
    print(
        f"正确率：{result.accuracy:.2%} ({summary['correct']}/{summary['count']}) | loss={result.loss:.4f}"
    )


def classify(args, model):
    # 普通照片需统一背景和重心。采样器已处理过的图片只需按原构图读取，重复裁剪会改变输入。
    if args.image:
        with Image.open(args.image) as source:
            image = prepare_digit(source)
    elif args.sample:
        image = read_sample(args.sample)
    else:
        test = mnist(args.data, False, args.download)
        # 显式拒绝负下标，防止用户误输 -1 时 Python 自动选中最后一张图。
        if not 0 <= args.index < len(test):
            raise ValueError(f"--index 范围为 0 到 {len(test) - 1}")
        image, label = test[args.index]
        print(f"真实标签：{label.item()}")
    # topk 同时返回降序分数和对应类别编号。第 0 项是最高分，类别值不一定是数字 0。
    scores, digits = predict(model, image, args.model, args.device).topk(3)
    print(f"预测结果：{digits[0].item()}")
    print(
        "前三名："
        + "  ".join(f"{d.item()} ({s.item():.2%})" for d, s in zip(digits, scores, strict=True))
    )


def main(argv=None):
    # argv=None 时读取终端参数。兼容脚本和测试可直接传字符串列表，无需改写全局 sys.argv。
    cli = parser()
    args = cli.parse_args(argv)
    try:
        # lr 和 seed 只在两个训练子命令中注册。必须在构建模型前设种子，才能控制随机初始化。
        if hasattr(args, "lr"):
            if not 0 <= args.seed < 2**63:
                raise ValueError("--seed 应为 0 至 2^63-1 的整数")
            if not math.isfinite(args.lr) or args.lr <= 0:
                raise ValueError("--lr 必须是有限正数")
            torch.manual_seed(args.seed)
        # 若初始权重已经见过本轮划出的验证图，换个种子也无法消除这种数据泄漏。
        if args.command == "train" and args.weights:
            print("已指定初始权重。请确保它未使用本次验证集，避免验证分数偏高。")
        args.device = select_device(args.device)
        # 预览和采集只处理画面，不做推理。提前返回可避免打开摄像头时依赖模型文件。
        if args.command == "camera" and args.mode != "recognize":
            from .live import camera

            return camera(args, None)
        # 只有 train 在缺省权重时从零开始。微调、评估和交互识别默认选用随附的参数文件。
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
    # 把可预期的配置、文件和加载错误转换成命令行错误，保留非零退出状态供脚本判断失败。
    except FileExistsError as exc:
        cli.error(f"输出目录已存在：{exc.filename}，请指定新的 --out")
    except (OSError, RuntimeError, ValueError, pickle.UnpicklingError, EOFError) as exc:
        cli.error(str(exc))
