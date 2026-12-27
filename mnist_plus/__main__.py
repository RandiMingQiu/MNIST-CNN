"""选择验证集方案、评估固定模型，或识别单张数字。"""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision.transforms.functional import pil_to_tensor

from .data import RAW, ROOT, inputs, test_set
from .inference import load_selected, select


@torch.inference_mode()
def evaluate(model, dataset):
    # shuffle=False 保证错例编号对应原始文件。所有图片都计入分母。
    predictions, targets = [], []
    for images, labels in DataLoader(dataset, batch_size=64, shuffle=False):
        predictions.append(model(inputs(images)))
        targets.append(labels)
    scores = torch.cat(predictions)
    labels = torch.cat(targets)
    digits = scores.argmax(1)
    matrix = torch.bincount(10 * labels + digits, minlength=100).reshape(10, 10)
    errors = [
        dict(index=i, label=int(labels[i]), prediction=int(digits[i]))
        for i in torch.where(labels != digits)[0].tolist()
    ]
    correct = len(dataset) - len(errors)
    return dict(
        count=len(dataset),
        correct=correct,
        accuracy=correct / len(dataset),
        loss=F.cross_entropy(scores, labels).item(),
        confusion_matrix=matrix.tolist(),
        errors=errors,
    )


def save_result(path, report):
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        # 已有的运行记录保留，方便回看当时选择模型的依据。
        with path.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
            f.write("\n")


@torch.inference_mode()
def predict(model, args):
    if args.sample:
        with Image.open(args.sample) as source:
            if source.size != (28, 28):
                raise ValueError("--sample 需要预处理好的 28×28 黑底亮字图片")
            image = pil_to_tensor(source.convert("L"))[0]
    else:
        if not 0 <= args.index < 10000:
            raise ValueError("--index 范围为 0 到 9999")
        image, label = test_set(args.raw)[args.index]
        print(f"标签 {label.item()}")
    scores = model(inputs(image.unsqueeze(0)))[0].softmax(0)
    for digit in scores.argsort(descending=True)[:3]:
        print(f"{digit.item()}  {scores[digit].item():.4%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("select", "在 6,000 张验证图上选择预测方式"),
        ("evaluate", "按已选方案评估完整测试集"),
        ("predict", "打印单张图片的前三名"),
    ):
        cmd = sub.add_parser(name, help=help_text)
        cmd.add_argument("--raw", type=Path, default=RAW, help="MNIST 解压后的 IDX 文件目录")
        cmd.add_argument("--weights", type=Path, default=ROOT / "weights", help="权重目录")
        if name == "select":
            cmd.add_argument("--first-round", action="store_true", help="只比较第一轮的三份权重")
        else:
            cmd.add_argument("--selection", type=Path, default=ROOT / "results/selection.json")
        if name == "predict":
            group = cmd.add_mutually_exclusive_group()
            group.add_argument("--sample", type=Path, help="28×28 黑底亮字图片")
            group.add_argument("--index", type=int, default=0)
        else:
            cmd.add_argument(
                "--out", type=Path, required=name == "select", help="输出到新 JSON 文件"
            )
    args = parser.parse_args()
    torch.set_num_threads(2)
    try:
        if args.command == "select":
            report = select(args.raw, args.weights, first_round=args.first_round)
            save_result(args.out, report)
            print(f"验证集 {report['count']} 张，选中 {report['selected']}")
            return
        model = load_selected(args.weights, args.selection)
        if args.command == "predict":
            return predict(model, args)
        report = evaluate(model, test_set(args.raw))
        report["members"] = list(model.members)
        report["views"] = model.count
        save_result(args.out, report)
        print(
            f"测试集 {report['correct']} / {report['count']}，准确率 {report['accuracy']:.2%}，错 {len(report['errors'])} 张"
        )
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
