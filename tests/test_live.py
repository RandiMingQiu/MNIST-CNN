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

# 没装 OpenCV 时只跳过这个测试类，其他测试照常跑。
try:
    import cv2
except ImportError:
    cv2 = None


@unittest.skipUnless(cv2, "交互测试需安装 requirements-camera.txt")
class LiveTests(unittest.TestCase):
    def setUp(self):
        # 故意用小画面，取景框坐标若写死成 640×480 下的值就会越界。
        self.frame = np.full((180, 320, 3), 255, dtype=np.uint8)
        # 画线、转灰度和二值化仍用 OpenCV。底层接口要整数，不能直接传 Mock 包装过的常量。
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
        # 让窗口一直处于可见状态，直到模拟按下 q 才退出。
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
        # 第一帧按 7 保存，第二帧按 q 退出。各传一份副本，上一帧画的框才不会带到下一帧。
        self.cap.read.side_effect = [(True, self.frame.copy()), (True, self.frame.copy())]
        self.cv.waitKey = Mock(side_effect=[ord("7"), ord("q")])
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("MNIST.digits.live.opencv", return_value=self.cv),
        ):
            self.args.samples = Path(folder)
            camera(self.args, None)
            # 用微调时的读取函数打开刚存的图，同时检查目录名和尺寸。
            x, y = samples(self.args.samples)[0]
            self.assertEqual(y.item(), 7)
            self.assertEqual(x.shape, (28, 28))
        self.cap.release.assert_called_once()
        self.cv.destroyAllWindows.assert_called_once()

    def test_read_failure(self):
        # 读帧中途失败也得释放设备。
        self.cap.read.return_value = (False, None)
        with (
            patch("MNIST.digits.live.opencv", return_value=self.cv),
            self.assertRaises(RuntimeError),
        ):
            camera(self.args, None)
        self.cap.release.assert_called_once()

    def test_draw_and_clear(self):
        def stroke(title, callback):
            # 用窗口注册的回调画一笔。
            callback(cv2.EVENT_LBUTTONDOWN, 120, 100, 1, None)
            callback(cv2.EVENT_MOUSEMOVE, 155, 220, 1, None)
            callback(cv2.EVENT_LBUTTONUP, 155, 220, 0, None)

        self.cv.setMouseCallback = Mock(side_effect=stroke)
        self.cv.waitKey = Mock(side_effect=[ord("c"), ord("q")])
        with patch("MNIST.digits.live.opencv", return_value=self.cv):
            draw(self.args, build_model("cnn", WEIGHTS["cnn"]))
        # 清空后提示文字还在，只检查左上角的画布。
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
        # 合成字只用来触发识别，具体预测成几不影响这项测试。
        self.assertIn("Digit:", self.cv.putText.call_args.args[1])
        self.cap.release.assert_called_once()
