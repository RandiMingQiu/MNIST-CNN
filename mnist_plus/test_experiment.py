"""不依赖测试集的检查。训练、方案选择和单图推理分别测试。"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import TensorDataset

from .__main__ import evaluate
from .data import BLACK, inputs, training_split
from .inference import Ensemble, load_selected, rank_candidates, select, views
from .network import RECIPES, CNNPlus, DeepCNN, augment
from .train import fit
from .train_ema import transform, update_ema


class ExperimentTests(unittest.TestCase):
    def test_split(self):
        # 用原始下标代替图片内容。即使换了初始化种子，三个模型也应使用同一划分。
        with patch("mnist_plus.data._read", return_value=range(60000)) as read:
            train, val = training_split()
            self.assertEqual(read.call_args.args[1:], ("train", 60000))
            self.assertEqual((len(train), len(val)), (54000, 6000))
            self.assertTrue(set(train.indices).isdisjoint(val.indices))
            self.assertEqual(sorted(train.indices + val.indices), list(range(60000)))
            torch.manual_seed(17)
            self.assertEqual(val.indices, training_split()[1].indices)

    def test_augment(self):
        raw = torch.zeros(4, 28, 28, dtype=torch.uint8)
        raw[:3, 5:23, 11:16] = 255
        x = inputs(raw)
        saved = x.clone()
        for elastic in (False, True):
            torch.manual_seed(5)
            a = augment(x, elastic=elastic)
            torch.manual_seed(5)
            b = augment(x, elastic=elastic)
            torch.testing.assert_close(x, saved)
            torch.testing.assert_close(a, b)
            # 三个副本独立变形，第四张空白图不能出现灰边。
            torch.testing.assert_close(a[3], x[3])
            self.assertFalse(torch.equal(a[0], a[1]))

    def test_views(self):
        # 左上角的一点向外平移后应该消失，不能从右边或底边绕回来。
        raw = torch.zeros(2, 28, 28, dtype=torch.uint8)
        raw[0, 0, 0] = 255
        raw[1, 10, 12] = 255
        x = inputs(raw)
        actual = list(views(x, 9))
        self.assertEqual(len(actual), 9)
        torch.testing.assert_close(actual[0], x)
        self.assertTrue(all(v[0, 0, -1, -1].item() < BLACK + 1e-5 for v in actual))
        expected = torch.zeros_like(raw)
        expected[0, 0, :2] = 51
        expected[0, 1, 0] = 51
        expected[1, 9:12, 12] = 51
        expected[1, 10, 11:14] = 51
        torch.testing.assert_close(torch.stack(actual[:5]).mean(0), inputs(expected))

    def test_model_shapes_and_batch_order(self):
        batch = torch.randn(3, 1, 28, 28)
        members = {k: recipe[0]() for k, recipe in RECIPES.items()}
        members["deep"] = DeepCNN()
        model = Ensemble(members, 5).eval()
        with torch.inference_mode():
            result = model(batch)
            self.assertEqual(result.shape, (3, 10))
            single = torch.cat([model(img[None]) for img in batch])
            torch.testing.assert_close(result, single, atol=1e-5, rtol=1e-4)

    def test_ema_weights_and_statistics(self):
        # BN 的统计量跟权重一起平滑，整数计数器不能做浮点插值。
        net = nn.BatchNorm2d(2)
        average = nn.BatchNorm2d(2).eval()
        with torch.no_grad():
            net.weight.fill_(5)
            net.running_mean.fill_(4)
            net.num_batches_tracked.fill_(8)
        update_ema(average, net, 0.75)
        torch.testing.assert_close(average.weight, torch.full((2,), 2.0))
        torch.testing.assert_close(average.running_mean, torch.ones(2))
        self.assertEqual(average.num_batches_tracked.item(), 8)
        blank = torch.full((5, 1, 28, 28), BLACK)
        torch.testing.assert_close(transform(blank), blank)

    def test_ranking(self):
        # 准确率优先。同为全对时，交叉熵更小的方案应排在前面。
        y = torch.tensor([0, 1])
        scores = {
            "good": torch.eye(2).repeat(9, 1, 1),
            "better": 2 * torch.eye(2).repeat(9, 1, 1),
            "bad": -torch.eye(2).repeat(9, 1, 1),
        }
        ranked = rank_candidates(scores, y)
        self.assertEqual(len(ranked), 21)
        self.assertEqual(ranked[0]["members"], ["better"])
        self.assertEqual(ranked[-1]["correct"], 0)

    def test_fit_and_select_without_test_data(self):
        # 60 张合成图，切出 6 张验证图。训练和选模型都只能请求 train 文件。
        fake = TensorDataset(
            torch.randint(256, (60, 28, 28), dtype=torch.uint8), torch.arange(60) % 10
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("mnist_plus.data._read", return_value=fake) as read,
            patch.dict(RECIPES, {"affine": (CNNPlus, 42, 1, 1)}, clear=True),
        ):
            root = Path(tmp)
            fit("affine", root / "train", raw=root)
            (root / "train/best.pth").rename(root / "affine.pth")
            report = select(root, root, first_round=True)
            self.assertEqual(report["count"], 6)
            self.assertEqual([c.args[1] for c in read.call_args_list], ["train", "train"])
            path = root / "selection.json"
            path.write_text(json.dumps(report))
            model = load_selected(root, path)
            self.assertFalse(model.training)
            # 选定模型后若权重被替换，评估前应报告不一致。
            (root / "affine.pth").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "权重不同"):
                load_selected(root, path)

    def test_evaluate_counts_every_image(self):
        # 固定预测 0。第 65 张单独成批，若被漏掉就会得到错误的 100%。
        model = nn.Sequential(nn.Flatten(), nn.Linear(784, 10))
        nn.init.zeros_(model[1].weight)
        nn.init.zeros_(model[1].bias)
        labels = torch.zeros(65, dtype=torch.long)
        labels[-1] = 4
        images = torch.zeros(65, 28, 28, dtype=torch.uint8)
        report = evaluate(model.eval(), TensorDataset(images, labels))
        self.assertEqual(report["accuracy"], 64 / 65)
        self.assertEqual(report["confusion_matrix"][4][0], 1)
        self.assertEqual(report["errors"], [dict(index=64, label=4, prediction=0)])
