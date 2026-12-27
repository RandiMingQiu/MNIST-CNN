"""离线测试，直接使用仓库随附的历史权重和 MNIST 数据。"""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageOps
from torch.utils.data import DataLoader, TensorDataset

from MNIST.digits.cli import main
from MNIST.digits.data import inputs, mnist, prepare_digit, samples, split_train
from MNIST.digits.engine import evaluate, predict, train_epoch
from MNIST.digits.models import ROOT, WEIGHTS, build_model


class DataTests(unittest.TestCase):
    def test_normalization(self):
        # 只看 0 和 255 就能发现重复缩放。MLP 应得到 0 和 1，CNN 还要做标准化。
        raw = torch.tensor([[[0, 255]]], dtype=torch.uint8)
        x = inputs(raw, "mlp")
        self.assertEqual(x.tolist(), [[[[0.0, 1.0]]]])
        for name in ("cnn", "pro"):
            torch.testing.assert_close(inputs(raw, name), (x - 0.1307) / 0.3081)

    def test_crop_and_invert(self):
        # 把细竖线画在长方形画布右侧，检查反色和居中。
        image = Image.new("L", (120, 80), 255)
        ImageDraw.Draw(image).rectangle((70, 10, 80, 70), fill=0)
        x = prepare_digit(image)
        self.assertEqual(x.shape, (28, 28))
        torch.testing.assert_close(x, prepare_digit(ImageOps.invert(image)))
        # 长边缩到 20 后仍应是细线。画布中心在两列之间，取整允许偏半个像素。
        self.assertEqual(x.any(dim=1).sum(), 20)
        self.assertLess(x.any(dim=0).sum(), 5)
        self.assertLessEqual(abs(x.nonzero()[:, 1].float().mean() - 13.5), 0.5)

    def test_blank(self):
        # 空白图应在裁剪前报错。
        with self.assertRaises(ValueError):
            prepare_digit(Image.new("L", (100, 80), 255))

    def test_missing_classes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            # 空目录要报错。只有两个不相邻的数字时，也要保留它们的原标签。
            with self.assertRaises(ValueError):
                samples(root)
            for label in ("3", "7"):
                (root / label).mkdir()
                Image.new("L", (28, 28)).save(root / label / "a.png")
            self.assertEqual(samples(root).tensors[1].tolist(), [3, 7])

    def test_split(self):
        # 用下标代替图片，直接比较两组里有哪些样本。
        train, val = split_train(range(100), 42)
        self.assertEqual(len(train), 90)
        self.assertEqual(len(val), 10)
        self.assertFalse(set(train.indices) & set(val.indices))
        self.assertEqual(val.indices, split_train(range(100), 42)[1].indices)


class ModelTests(unittest.TestCase):
    def test_original_checkpoints(self):
        # 三份权重都识别同一张图。subTest 会标出失败的那一份。
        x, label = mnist(ROOT / "data", False)[0]
        for name, path in WEIGHTS.items():
            with self.subTest(name=name):
                model = build_model(name, path)
                scores = predict(model, x, name, "cpu")
                self.assertFalse(model.training)
                self.assertEqual(scores.shape, (10,))
                self.assertAlmostEqual(scores.sum().item(), 1.0, places=5)
                self.assertEqual(scores.argmax(), label)
                # 忘记关 Dropout 时，第一名可能碰巧没变，所以比较全部十个分数。
                torch.testing.assert_close(scores, predict(model, x, name, "cpu"))

    def test_wrong_architecture(self):
        # 故意用 MLP 读 CNN 权重，检查报错能否指出结构不匹配。
        with self.assertRaisesRegex(ValueError, "不匹配"):
            build_model("mlp", WEIGHTS["cnn"])

    def test_update(self):
        for name in ("mlp", "cnn"):
            model = build_model(name)
            # clone 留住更新前的参数。随机图只用来检查权重有没有变。
            before = model.fc1.weight.detach().clone()
            # 五张分成 3 + 2，展平时写死批大小会在第二批出错。
            data = TensorDataset(
                torch.randint(256, (5, 28, 28), dtype=torch.uint8), torch.arange(5)
            )
            train_epoch(
                model,
                DataLoader(data, batch_size=3),
                torch.optim.SGD(model.parameters(), lr=0.01),
                name,
                "cpu",
            )
            self.assertFalse(torch.equal(before, model.fc1.weight))

    def test_matrix_and_weighted_loss(self):
        # 固定预测为 1，把一张错图单独留在最后一批。
        model = build_model("mlp")
        with torch.no_grad():
            # 权重清零后，输出只由偏置决定。
            model.fc2.weight.zero_()
            model.fc2.bias.zero_()
            model.fc2.bias[1] = 3
        y = torch.tensor([1, 1, 4])
        data = TensorDataset(torch.zeros(3, 28, 28, dtype=torch.uint8), y)
        result = evaluate(model, DataLoader(data, batch_size=2), "mlp", "cpu", max_errors=1)
        self.assertEqual(result.accuracy, 2 / 3)
        # 4 被认成 1，计数应落在 [4, 1]。矩阵写反时这条检查会失败。
        self.assertEqual(result.matrix[4, 1], 1)
        self.assertEqual(result.errors[0][1:], (4, 1))
        # 一次算完所有样本作对照。两批大小不同，直接平均批损失就对不上。
        expected = torch.nn.functional.cross_entropy(model.fc2.bias.expand(3, -1), y)
        self.assertAlmostEqual(result.loss, expected.item(), places=5)

    def test_train_and_evaluate(self):
        # 每次用新目录，防止误读上次生成的文件。
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "train"
            # 8 + 8 + 1，报告和矩阵都不能漏掉最后一张。
            args = ["--device", "cpu", "--limit", "17", "--batch-size", "8"]
            main(["train", "--epochs", "1", "--out", str(out), *args])
            self.assertTrue((out / "loss.png").exists())
            self.assertTrue((out / "last.pth").exists())
            report = Path(folder) / "test"
            # 把刚写出的 best.pth 交给评估命令重新加载。
            main(["evaluate", "--weights", str(out / "best.pth"), "--out", str(report), *args])
            self.assertTrue((report / "evaluation.png").exists())
            summary = json.loads((report / "metrics.json").read_text())
            self.assertEqual(summary["count"], 17)
            self.assertEqual(sum(map(sum, summary["confusion_matrix"])), 17)

    def test_finetune_and_reload(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "fine"
            main(["finetune", "--epochs", "1", "--device", "cpu", "--out", str(out)])
            # 微调只写 last.pth。和原权重逐项比较，排除原样保存的情况。
            self.assertFalse((out / "best.pth").exists())
            model = build_model("cnn", out / "last.pth")
            original = build_model("cnn", WEIGHTS["cnn"])
            self.assertFalse(torch.equal(original.fc3.weight, model.fc3.weight))
