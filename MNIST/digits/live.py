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
    # 有些 Linux 后端在没有显示服务时会直接退出，等到 namedWindow 再捕获异常就晚了。
    if sys.platform.startswith("linux") and not (
        os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")
    ):
        raise RuntimeError("未检测到图形桌面，请在本机运行，或使用 predict --image")
    return cv2


def draw(args, model):
    cv = opencv()
    title = "MNIST | Draw one digit"
    # canvas 只留灰度笔迹。提示文字和分数画在 frame 上，避免一起送进模型。
    canvas = np.zeros((320, 320), dtype=np.uint8)
    # 鼠标移动时把相邻两点连起来，快速拖动时笔画才不会断。
    previous = None
    dirty = True

    def on_mouse(event, x, y, flags, _):
        # 回调会重新赋值给 previous 和 dirty。canvas 只改像素，不需要重新绑定。
        nonlocal previous, dirty
        # 抬笔或移出画布就断开，否则下一笔会和上一笔的末尾连起来。
        if event == cv.EVENT_LBUTTONUP or not (0 <= x < 320 and 0 <= y < 320):
            previous = None
        elif event == cv.EVENT_LBUTTONDOWN or flags & cv.EVENT_FLAG_LBUTTON:
            # 刚落笔时起点和终点相同，单击也能画出一个点。
            cv.line(
                canvas, previous or (x, y), (x, y), color=255, thickness=19, lineType=cv.LINE_AA
            )
            previous = (x, y)
            dirty = True

    try:
        cv.namedWindow(title)
        cv.setMouseCallback(title, on_mouse)
        while True:
            # 手写板没变化时，沿用上一帧的预测。
            if dirty:
                # 左上角 320×320 是画布，数组按 [行, 列, 通道] 排列，颜色顺序为 BGR。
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
                # 模型只有 0～9 十个选项，空画布也会猜一个数，所以先检查有没有笔迹。
                if canvas.any():
                    image = prepare_digit(Image.fromarray(canvas))
                    scores, digits = predict(model, image, args.model, args.device).topk(3)
                    # 满格 200 像素代表概率 1。前三名的分数加起来可以小于 1。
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
            # waitKey 还会处理窗口和鼠标事件，没有重绘时也要调用。
            key = cv.waitKey(20) & 255
            if key in (27, ord("q")) or cv.getWindowProperty(title, cv.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("c"):
                # 清空后也要忘掉上一笔的终点。
                canvas.fill(0)
                dirty = True
                previous = None
    finally:
        cv.destroyAllWindows()


def camera_input(cv, frame):
    """返回灰度小图和取景框 (x, y, 边长)。没检测到笔迹时小图为 None。"""
    height, width = frame.shape[:2]
    # 取短边的一半。640×480 的画面对应边长 240、左上角 (200, 120)。
    side = min(height, width) // 2
    x, y = (width - side) // 2, (height - side) // 2
    region = frame[y : y + side, x : x + side]
    # 切片与原帧共用内存，要在画绿框前转成独立的灰度图。
    gray = cv.cvtColor(region, cv.COLOR_BGR2GRAY)
    gray = cv.GaussianBlur(gray, (5, 5), 0)
    image = None
    # ptp 是灰度极差。空白纸面也有噪点，对比度太低时跳过二值化。
    if np.ptp(gray) >= 35:
        # Otsu 按本帧的灰度分布选阈值，反色后非零像素就是候选笔迹。
        _, mask = cv.threshold(gray, 0, 255, cv.THRESH_BINARY_INV | cv.THRESH_OTSU)
        # 笔迹占比太小可能是噪点，太大可能拍到了阴影。两个阈值都可以按光照调整。
        if 0.005 < np.count_nonzero(mask) / mask.size < 0.65:
            image = prepare_digit(Image.fromarray(mask))
    return image, (x, y, side)


def camera(args, model):
    # preview 直接显示画面，capture 保存样本，只有 recognize 用到模型。
    cv = opencv()
    title = "MNIST | Q: quit | Capture: 0-9"
    cap = cv.VideoCapture(args.camera)
    # 只留最近五帧。帧数越多，分数越稳，换字时也越慢。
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
                    # 纸移开后清空队列，下一个字从第一帧重新算。
                    recent.clear()
                    message = "Show one digit"
                else:
                    # 右上角放大模型收到的 28×28 小图。用最近邻插值，方便看清单个像素。
                    size = max(1, side // 3)
                    thumbnail = cv.resize(
                        image.numpy(), (size, size), interpolation=cv.INTER_NEAREST
                    )
                    frame[:size, -size:] = cv.cvtColor(thumbnail, cv.COLOR_GRAY2BGR)
                    if model is not None:
                        # 一帧一行，每列对应一个数字。按列平均，保留每帧的概率信息。
                        recent.append(predict(model, image, args.model, args.device))
                        scores = torch.stack(list(recent)).mean(0)
                        message = f"Digit: {scores.argmax().item()}  {scores.max().item():.1%}"
                cv.putText(
                    frame, message, (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.75, (55, 220, 145), 2
                )
            cv.imshow(title, frame)
            key = cv.waitKey(10) & 255
            if key in (27, ord("q")) or cv.getWindowProperty(title, cv.WND_PROP_VISIBLE) < 1:
                break
            # 按键给出真实标签。只存当前的 28×28 小图，原始画面不落盘。
            if args.mode == "capture" and image is not None and ord("0") <= key <= ord("9"):
                # 例如按 7 就写入 7/，文件名用纳秒时间戳区分连续按键。
                path = args.samples / chr(key) / f"{time_ns()}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(image.numpy()).save(path)
                print(f"已保存：{path}")
    finally:
        # 读帧失败时也要释放相机，否则下次打开可能提示设备占用。
        cap.release()
        cv.destroyAllWindows()
