"""测试交互程序的输入和资源释放，不需要摄像头或桌面。"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from MNIST.digits.data import samples
from MNIST.digits.live import camera, camera_input, draw
from MNIST.digits.models import WEIGHTS, build_model

# 基础依赖不包含 OpenCV。延迟到测试类上跳过交互检查，避免阻断其他离线测试的发现。
try:
    import cv2
except ImportError:
    cv2 = None


@unittest.skipUnless(cv2, "交互测试需安装 requirements-camera.txt")
class LiveTests(unittest.TestCase):
    def setUp(self):
        # 用小尺寸白底画面代替真实摄像头，能发现把取景框坐标写死在高分辨率上的问题。
        self.frame = np.full((180, 320, 3), 255, dtype=np.uint8)
        # 保留真实的 OpenCV 画线、颜色转换和二值化操作。枚举常量必须还原成原生整数供底层函数使用。
        self.cv = Mock(wraps=cv2)
        for key in (
            "FONT_HERSHEY_SIMPLEX",
            "LINE_AA",
            "INTER_NEAREST",
            "COLOR_GRAY2BGR",
            "COLOR_BGR2GRAY",
            "THRESH_BINARY_INV",
            "THRESH_OTSU",
            "WND_PROP_VISIBLE",
            "EVENT_LBUTTONDOWN",
            "EVENT_FLAG_LBUTTON",
            "EVENT_LBUTTONUP",
        ):
            setattr(self.cv, key, getattr(cv2, key))
        # 只替换窗口和设备交互。返回可见状态，确保测试由预设按键退出而非提前检测到窗口关闭。
        self.cv.getWindowProperty = Mock(return_value=1)
        self.cv.destroyAllWindows = Mock()
        self.cv.imshow = Mock()
        self.cv.namedWindow = Mock()
        self.cap = Mock()
        self.cv.VideoCapture = Mock(return_value=self.cap)
        self.args = SimpleNamespace(camera=0, mode="capture", model="cnn", device="cpu")

    def test_blank_and_capture(self):
        self.assertIsNone(camera_input(cv2, self.frame)[0])
        cv2.putText(self.frame, "7", (138, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 0, 0), 4)
        # 第一次按 7 保存，第二次按 q 退出。每次返回独立副本，防止图上的提示文字混进下一帧。
        self.cap.read.side_effect = [(True, self.frame.copy()), (True, self.frame.copy())]
        self.cv.waitKey = Mock(side_effect=[ord("7"), ord("q")])
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("MNIST.digits.live.opencv", return_value=self.cv),
        ):
            self.args.samples = Path(folder)
            camera(self.args, None)
            # 用微调读取器反向验证相机输出，检查类别目录和图像尺寸是否能直接复用。
            x, y = samples(self.args.samples)[0]
            self.assertEqual(y.item(), 7)
            self.assertEqual(x.shape, (28, 28))
        self.cap.release.assert_called_once()
        self.cv.destroyAllWindows.assert_called_once()

    def test_read_failure(self):
        # 模拟设备已打开但读帧失败，确认异常不会绕过 finally 中的设备释放。
        self.cap.read.return_value = (False, None)
        with (
            patch("MNIST.digits.live.opencv", return_value=self.cv),
            self.assertRaises(RuntimeError),
        ):
            camera(self.args, None)
        self.cap.release.assert_called_once()

    def test_draw_and_clear(self):
        def stroke(title, callback):
            # 按真实事件顺序模拟落笔、拖动、抬笔，触发程序注册的鼠标回调。
            callback(cv2.EVENT_LBUTTONDOWN, 120, 100, 1, None)
            callback(cv2.EVENT_MOUSEMOVE, 155, 220, 1, None)
            callback(cv2.EVENT_LBUTTONUP, 155, 220, 0, None)

        self.cv.setMouseCallback = Mock(side_effect=stroke)
        self.cv.waitKey = Mock(side_effect=[ord("c"), ord("q")])
        with patch("MNIST.digits.live.opencv", return_value=self.cv):
            draw(self.args, build_model("cnn", WEIGHTS["cnn"]))
        # 仅检查左上角的笔迹区域。清空后右侧和底部仍然有界面文字，不能断言整个窗口全黑。
        drawn, cleared = self.cv.imshow.call_args_list
        self.assertTrue(drawn.args[1][:320, :320].any())
        self.assertFalse(cleared.args[1][:320, :320].any())

    def test_recognize(self):
        cv2.putText(self.frame, "7", (138, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 0, 0), 4)
        self.cap.read.return_value = (True, self.frame)
        self.cv.waitKey = Mock(return_value=ord("q"))
        self.args.mode = "recognize"
        with patch("MNIST.digits.live.opencv", return_value=self.cv):
            camera(self.args, build_model("cnn", WEIGHTS["cnn"]))
        # 合成字体只用来触发识别路径。检查叠加结果是否出现，不把某一种字体上的预测当作准确率标准。
        self.assertIn("Digit:", self.cv.putText.call_args.args[1])
        self.cap.release.assert_called_once()
