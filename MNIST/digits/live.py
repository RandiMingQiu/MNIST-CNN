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
    # 把可选依赖留在交互入口内。只用命令行训练或预测的环境无需安装 OpenCV。
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "请先安装交互依赖：python -m pip install -r requirements-camera.txt"
        ) from exc
    # 部分 Linux 图形后端在无显示服务时创建窗口会直接终止进程，提前给出可用的离线入口。
    if sys.platform.startswith("linux") and not (
        os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")
    ):
        raise RuntimeError("未检测到图形桌面，请在本机运行，或使用 predict --image")
    return cv2


def draw(args, model):
    cv = opencv()
    title = "MNIST | Draw one digit"
    # canvas 只存 8 位灰度笔迹。按钮文字和分数单独画在彩色 frame 上，不能进入模型输入。
    canvas = np.zeros((320, 320), dtype=np.uint8)
    # previous 记录上一采样点，用于连接快速拖动产生的离散坐标。dirty 表示下一帧需要重画。
    previous = None
    dirty = True

    def on_mouse(event, x, y, flags, _):
        # 回调要替换外层的坐标与刷新标志。画布通过原地绘制修改，因此无需重新绑定 canvas。
        nonlocal previous, dirty
        # 抬笔或移出画布时断开路径，避免下一笔与旧笔画之间出现横穿画布的连线。
        if event == cv.EVENT_LBUTTONUP or not (0 <= x < 320 and 0 <= y < 320):
            previous = None
        elif event == cv.EVENT_LBUTTONDOWN or flags & cv.EVENT_FLAG_LBUTTON:
            # 第一点的起终点相同，单击也会留下圆点。后续连线用抗锯齿保留边缘灰度。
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
                # NumPy 按 [行, 列, 颜色通道] 索引，OpenCV 颜色顺序为 BGR。左上角 320×320 对应鼠标区域。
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
                # 空画布不属于十个数字中的任何一类。清空后跳过识别，并通过新建的 frame 清除旧分数。
                if canvas.any():
                    image = prepare_digit(Image.fromarray(canvas))
                    scores, digits = predict(model, image, args.model, args.device).topk(3)
                    # 每一项配对显示数字和它自己的分数。长度按原始概率换算，前三项不再单独归一化。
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
            # waitKey 同时驱动窗口事件和鼠标回调。即使没有重绘也必须调用，取低 8 位与按键码比较。
            key = cv.waitKey(20) & 255
            if key in (27, ord("q")) or cv.getWindowProperty(title, cv.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("c"):
                # 原地清除墨迹，并丢弃上一笔的坐标，下一次鼠标移动会重新开始一笔。
                canvas.fill(0)
                dirty = True
                previous = None
    finally:
        cv.destroyAllWindows()


def camera_input(cv, frame):
    """在原帧上取中心正方形，绘制提示框之前先复制并处理像素。"""
    # 返回 (处理后的单张图或 None, (左上角 x, 左上角 y, 边长))，即使没有笔迹也能绘制取景框。
    height, width = frame.shape[:2]
    # 以短边的一半为边长，保证横屏和竖屏都能放下完整方框。数组切片顺序是先 y 后 x。
    side = min(height, width) // 2
    x, y = (width - side) // 2, (height - side) // 2
    region = frame[y : y + side, x : x + side]
    # region 是原帧的视图。先转灰度得到独立图像并降噪，避免后绘制的绿色提示框污染识别结果。
    gray = cv.cvtColor(region, cv.COLOR_BGR2GRAY)
    gray = cv.GaussianBlur(gray, (5, 5), 0)
    image = None
    # ptp 是最大灰度与最小灰度之差。低对比度空白帧跳过阈值分割，避免放大传感器噪声。
    if np.ptp(gray) >= 35:
        # 针对白纸黑字，用 Otsu 从当前帧选择阈值，再反转成黑底亮字。掩码中非零像素代表候选笔迹。
        _, mask = cv.threshold(gray, 0, 255, cv.THRESH_BINARY_INV | cv.THRESH_OTSU)
        # 过滤几乎全空或几乎被前景覆盖的画面。35、0.005 和 0.65 是采集经验值，可按光照实测调整。
        if 0.005 < np.count_nonzero(mask) / mask.size < 0.65:
            image = prepare_digit(Image.fromarray(mask))
    return image, (x, y, side)


def camera(args, model):
    # preview 只显示原帧，capture 生成训练图，recognize 才传入已加载权重的模型。
    cv = opencv()
    title = "MNIST | Q: quit | Capture: 0-9"
    cap = cv.VideoCapture(args.camera)
    # 队列达到五帧后自动丢弃最旧结果。窗口越长显示越平稳，切换到新数字时反应也越慢。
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
                    # 检测到空白就清空上一个数字的历史，避免下一张纸出现时混入旧结果。
                    recent.clear()
                    message = "Show one digit"
                else:
                    # 右上角放大的是实际输入的 28×28 灰度图。最近邻插值保留像素边界，便于检查裁剪和噪声。
                    size = max(1, side // 3)
                    thumbnail = cv.resize(
                        image.numpy(), (size, size), interpolation=cv.INTER_NEAREST
                    )
                    frame[:size, -size:] = cv.cvtColor(thumbnail, cv.COLOR_GRAY2BGR)
                    if model is not None:
                        # 每帧返回十个类别概率，堆叠成 [有效帧数, 10]，只沿时间维求平均。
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
            # 按下的数字键就是人工标签。只写当前有效的灰度小图，不保存原始视频帧和提示文字。
            if args.mode == "capture" and image is not None and ord("0") <= key <= ord("9"):
                # 父目录给 samples() 提供类别，纳秒时间戳减少连续采样时发生文件名冲突的机会。
                path = args.samples / chr(key) / f"{time_ns()}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(image.numpy()).save(path)
                print(f"已保存：{path}")
    finally:
        # 正常退出和读取失败都要归还设备，否则其他程序可能无法立即打开同一摄像头。
        cap.release()
        cv.destroyAllWindows()
