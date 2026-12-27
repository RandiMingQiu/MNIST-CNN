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
        # 只取像素范围的两个端点，就能检查是否多除了一次 255。MLP 保留 0 和 1，CNN 还会标准化。
        raw = torch.tensor([[[0, 255]]], dtype=torch.uint8)
        x = inputs(raw, "mlp")
        self.assertEqual(x.tolist(), [[[[0.0, 1.0]]]])
        for name in ("cnn", "pro"):
            torch.testing.assert_close(inputs(raw, name), (x - 0.1307) / 0.3081)

    def test_crop_and_invert(self):
        # 在非正方形画布上画偏右的细竖线，同时检查裁边、黑白反转、缩放和居中。
        image = Image.new("L", (120, 80), 255)
        ImageDraw.Draw(image).rectangle((70, 10, 80, 70), fill=0)
        x = prepare_digit(image)
        self.assertEqual(x.shape, (28, 28))
        torch.testing.assert_close(x, prepare_digit(ImageOps.invert(image)))
        # 竖线长边应为 20，短边仍应很窄。28 像素画布的中心在两列之间，允许半像素的取整误差。
        self.assertEqual(x.any(dim=1).sum(), 20)
        self.assertLess(x.any(dim=0).sum(), 5)
        self.assertLessEqual(abs(x.nonzero()[:, 1].float().mean() - 13.5), 0.5)

    def test_blank(self):
        # 没有对比度的输入应在裁剪前被拒绝，避免给空白画面硬分配一个数字。
        with self.assertRaises(ValueError):
            prepare_digit(Image.new("L", (100, 80), 255))

    def test_missing_classes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            # 空目录应报告数据缺失。随后只建两个不连续的类别，检测目录枚举是否误改了真实标签。
            with self.assertRaises(ValueError):
                samples(root)
            for label in ("3", "7"):
                (root / label).mkdir()
                Image.new("L", (28, 28)).save(root / label / "a.png")
            self.assertEqual(samples(root).tensors[1].tolist(), [3, 7])

    def test_split(self):
        # 直接使用下标做样本，排除图像内容的影响。验证分组比例、互斥性及固定种子下的可重复性。
        train, val = split_train(range(100), 42)
        self.assertEqual(len(train), 90)
        self.assertEqual(len(val), 10)
        self.assertFalse(set(train.indices) & set(val.indices))
        self.assertEqual(val.indices, split_train(range(100), 42)[1].indices)


class ModelTests(unittest.TestCase):
    def test_original_checkpoints(self):
        # 同一张已知样本逐一加载历史权重，用 subTest 标明出错的是哪一份模型文件。
        x, label = mnist(ROOT / "data", False)[0]
        for name, path in WEIGHTS.items():
            with self.subTest(name=name):
                model = build_model(name, path)
                scores = predict(model, x, name, "cpu")
                self.assertFalse(model.training)
                self.assertEqual(scores.shape, (10,))
                self.assertAlmostEqual(scores.sum().item(), 1.0, places=5)
                self.assertEqual(scores.argmax(), label)
                # 只检查第一名可能漏掉 Dropout 尚未关闭的问题，因此对比重复推理的全部十个分数。
                torch.testing.assert_close(scores, predict(model, x, name, "cpu"))

    def test_wrong_architecture(self):
        # 有意把卷积参数交给全连接网络，期望错误信息指出模型与文件不匹配。
        with self.assertRaisesRegex(ValueError, "不匹配"):
            build_model("mlp", WEIGHTS["cnn"])

    def test_update(self):
        for name in ("mlp", "cnn"):
            model = build_model(name)
            # 克隆更新前的权重以免共享存储。随机图只检查参数能否变化，不用它判断分类准确率。
            before = model.fc1.weight.detach().clone()
            # 5 张图分成 3 和 2 两批，顺便检查展平操作能否处理较小的尾批次。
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
        # 模型恒预测 1；最后一个小 batch 单独含有一个错例。
        model = build_model("mlp")
        with torch.no_grad():
            # 清除输出层权重，仅靠偏置控制 logits，使期望结果与随机初始化无关。
            model.fc2.weight.zero_()
            model.fc2.bias.zero_()
            model.fc2.bias[1] = 3
        y = torch.tensor([1, 1, 4])
        data = TensorDataset(torch.zeros(3, 28, 28, dtype=torch.uint8), y)
        result = evaluate(model, DataLoader(data, batch_size=2), "mlp", "cpu", max_errors=1)
        self.assertEqual(result.accuracy, 2 / 3)
        # 真值为 4、预测为 1 的错例只出现一次。这条断言也能捕获行列颠倒。
        self.assertEqual(result.matrix[4, 1], 1)
        self.assertEqual(result.errors[0][1:], (4, 1))
        # 整批一次性求交叉熵作为参照。若评估把大小不同的两批等权平均，结果就会不一致。
        expected = torch.nn.functional.cross_entropy(model.fc2.bias.expand(3, -1), y)
        self.assertAlmostEqual(result.loss, expected.item(), places=5)

    def test_train_and_evaluate(self):
        # 走真实命令行分派并读回文件。临时目录隔离每次实验，避免旧报告导致测试误通过。
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "train"
            # 17 张图按 8 张分批，最后只剩 1 张。报告中的总数和矩阵总和都应为 17。
            args = ["--device", "cpu", "--limit", "17", "--batch-size", "8"]
            main(["train", "--epochs", "1", "--out", str(out), *args])
            self.assertTrue((out / "loss.png").exists())
            self.assertTrue((out / "last.pth").exists())
            report = Path(folder) / "test"
            # 显式用训练产生的最佳权重评估，覆盖保存、重新构建模型与加载的完整路径。
            main(["evaluate", "--weights", str(out / "best.pth"), "--out", str(report), *args])
            self.assertTrue((report / "evaluation.png").exists())
            summary = json.loads((report / "metrics.json").read_text())
            self.assertEqual(summary["count"], 17)
            self.assertEqual(sum(map(sum, summary["confusion_matrix"])), 17)

    def test_finetune_and_reload(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "fine"
            main(["finetune", "--epochs", "1", "--device", "cpu", "--out", str(out)])
            # 自采微调没有独立验证集，只应保存最近权重。与原 CNN 比较，确认写出的确实是更新后的参数。
            self.assertFalse((out / "best.pth").exists())
            model = build_model("cnn", out / "last.pth")
            original = build_model("cnn", WEIGHTS["cnn"])
            self.assertFalse(torch.equal(original.fc3.weight, model.fc3.weight))
