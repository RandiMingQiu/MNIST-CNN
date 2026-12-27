"""旧入口，对应 python -m MNIST camera。"""

import sys

if __name__ == "__main__":
    if __package__:
        from .digits.cli import main
    else:
        from digits.cli import main

    # 屏幕上的数字取最近五帧的平均概率。用 --weights 可换成自己微调的模型。
    main(["camera"] + sys.argv[1:])
