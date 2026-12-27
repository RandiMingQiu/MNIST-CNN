"""旧入口，对应 python -m MNIST camera --model pro。"""

import sys

if __name__ == "__main__":
    if __package__:
        from .digits.cli import main
    else:
        from digits.cli import main

    # 识别框里的数字默认用 pro 权重。外接摄像头可试 --camera 1。
    main(["camera", "--model", "pro"] + sys.argv[1:])
