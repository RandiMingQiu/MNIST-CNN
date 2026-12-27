"""OpenCV 只在使用手写板或摄像头时导入。"""

import os
import sys
from collections import deque
from time import time_ns

import numpy as np
import torch
from PIL import Image

from .data import prepare_digit
from .engine import predict


def opencv():
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "请先安装交互依赖：python -m pip install -r requirements-camera.txt"
        ) from exc
    if sys.platform.startswith("linux") and not (
        os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")
    ):
        raise RuntimeError("未检测到图形桌面，请在本机运行，或使用 predict --image")
    return cv2


def draw(args, model):
    cv = opencv()
    title = "MNIST | Draw one digit"
    canvas = np.zeros((320, 320), dtype=np.uint8)
    previous = None
    dirty = True

    def on_mouse(event, x, y, flags, _):
        nonlocal previous, dirty
        if event == cv.EVENT_LBUTTONUP or not (0 <= x < 320 and 0 <= y < 320):
            previous = None
        elif event == cv.EVENT_LBUTTONDOWN or flags & cv.EVENT_FLAG_LBUTTON:
            cv.line(
                canvas, previous or (x, y), (x, y), color=255, thickness=19, lineType=cv.LINE_AA
            )
            previous = (x, y)
            dirty = True

    try:
        cv.namedWindow(title)
        cv.setMouseCallback(title, on_mouse)
        while True:
            # 只在笔迹变化时推理，等待键盘事件期间无需反复运行模型。
            if dirty:
                frame = np.full((370, 580, 3), (44, 33, 24), dtype=np.uint8)
                frame[:320, :320] = cv.cvtColor(canvas, cv.COLOR_GRAY2BGR)
                cv.putText(
                    frame,
                    "Draw with mouse     C: clear     Q: quit",
                    (16, 352),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    (255, 255, 255),
                    1,
                    cv.LINE_AA,
                )
                cv.putText(
                    frame, "TOP 3", (347, 53), cv.FONT_HERSHEY_SIMPLEX, 0.75, (205, 215, 218), 2
                )
                if canvas.any():
                    image = prepare_digit(Image.fromarray(canvas))
                    scores, digits = predict(model, image, args.model, args.device).topk(3)
                    for i, (digit, score) in enumerate(
                        zip(digits.tolist(), scores.tolist(), strict=True)
                    ):
                        y = 107 + 75 * i
                        color = (160, 228, 85) if i == 0 else (206, 185, 166)
                        cv.putText(
                            frame,
                            f"{digit}   {score:6.2%}",
                            (347, y),
                            cv.FONT_HERSHEY_SIMPLEX,
                            0.75,
                            color,
                            2,
                            cv.LINE_AA,
                        )
                        cv.line(frame, (347, y + 18), (347 + round(200 * score), y + 18), color, 6)
                cv.imshow(title, frame)
                dirty = False
            key = cv.waitKey(20) & 255
            if key in (27, ord("q")) or cv.getWindowProperty(title, cv.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("c"):
                canvas.fill(0)
                dirty = True
                previous = None
    finally:
        cv.destroyAllWindows()


def camera_input(cv, frame):
    """在原帧上取中心正方形，绘制提示框之前先复制并处理像素。"""
    height, width = frame.shape[:2]
    side = min(height, width) // 2
    x, y = (width - side) // 2, (height - side) // 2
    region = frame[y : y + side, x : x + side]
    gray = cv.cvtColor(region, cv.COLOR_BGR2GRAY)
    gray = cv.GaussianBlur(gray, (5, 5), 0)
    image = None
    if np.ptp(gray) >= 35:
        _, mask = cv.threshold(gray, 0, 255, cv.THRESH_BINARY_INV | cv.THRESH_OTSU)
        if 0.005 < np.count_nonzero(mask) / mask.size < 0.65:
            image = prepare_digit(Image.fromarray(mask))
    return image, (x, y, side)


def camera(args, model):
    cv = opencv()
    title = "MNIST | Q: quit | Capture: 0-9"
    cap = cv.VideoCapture(args.camera)
    recent = deque(maxlen=5)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"无法打开摄像头 {args.camera}，请检查权限、占用或 --camera 编号")
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("摄像头读取失败")
            image = None
            if args.mode != "preview":
                image, (x, y, side) = camera_input(cv, frame)
                cv.rectangle(frame, (x, y), (x + side, y + side), (55, 220, 145), 2)
                message = "Capture: press 0-9"
                if image is None:
                    recent.clear()
                    message = "Show one digit"
                else:
                    size = max(1, side // 3)
                    thumbnail = cv.resize(
                        image.numpy(), (size, size), interpolation=cv.INTER_NEAREST
                    )
                    frame[:size, -size:] = cv.cvtColor(thumbnail, cv.COLOR_GRAY2BGR)
                    if model is not None:
                        recent.append(predict(model, image, args.model, args.device))
                        # 平均概率，避免多数投票平票时随机跳动。
                        scores = torch.stack(list(recent)).mean(0)
                        message = f"Digit: {scores.argmax().item()}  {scores.max().item():.1%}"
                cv.putText(
                    frame, message, (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.75, (55, 220, 145), 2
                )
            cv.imshow(title, frame)
            key = cv.waitKey(10) & 255
            if key in (27, ord("q")) or cv.getWindowProperty(title, cv.WND_PROP_VISIBLE) < 1:
                break
            if args.mode == "capture" and image is not None and ord("0") <= key <= ord("9"):
                path = args.samples / chr(key) / f"{time_ns()}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(image.numpy()).save(path)
                print(f"已保存：{path}")
    finally:
        cap.release()
        cv.destroyAllWindows()
