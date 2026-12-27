"""旧入口，对应 python -m MNIST camera --mode capture。"""

import sys

if __name__ == "__main__":
    if __package__:
        from .digits.cli import main
    else:
        from digits.cli import main

    # 按 7 会把当前小图存进 7/。两次采集用不同的 --samples 目录，方便留一组做测试。
    main(["camera", "--mode", "capture"] + sys.argv[1:])
