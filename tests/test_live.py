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

try:
    import cv2
except ImportError:
    cv2 = None


@unittest.skipUnless(cv2, "交互测试需安装 requirements-camera.txt")
class LiveTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.full((180, 320, 3), 255, dtype=np.uint8)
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
        self.cap.read.side_effect = [(True, self.frame.copy()), (True, self.frame.copy())]
        self.cv.waitKey = Mock(side_effect=[ord("7"), ord("q")])
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("MNIST.digits.live.opencv", return_value=self.cv),
        ):
            self.args.samples = Path(folder)
            camera(self.args, None)
            x, y = samples(self.args.samples)[0]
            self.assertEqual(y.item(), 7)
            self.assertEqual(x.shape, (28, 28))
        self.cap.release.assert_called_once()
        self.cv.destroyAllWindows.assert_called_once()

    def test_read_failure(self):
        self.cap.read.return_value = (False, None)
        with (
            patch("MNIST.digits.live.opencv", return_value=self.cv),
            self.assertRaises(RuntimeError),
        ):
            camera(self.args, None)
        self.cap.release.assert_called_once()

    def test_draw_and_clear(self):
        def stroke(title, callback):
            callback(cv2.EVENT_LBUTTONDOWN, 120, 100, 1, None)
            callback(cv2.EVENT_MOUSEMOVE, 155, 220, 1, None)
            callback(cv2.EVENT_LBUTTONUP, 155, 220, 0, None)

        self.cv.setMouseCallback = Mock(side_effect=stroke)
        self.cv.waitKey = Mock(side_effect=[ord("c"), ord("q")])
        with patch("MNIST.digits.live.opencv", return_value=self.cv):
            draw(self.args, build_model("cnn", WEIGHTS["cnn"]))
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
        self.assertIn("Digit:", self.cv.putText.call_args.args[1])
        self.cap.release.assert_called_once()
