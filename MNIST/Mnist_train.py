"""旧入口，对应 python -m MNIST train --model mlp --epochs 15。"""

import sys

if __name__ == "__main__":
    if __package__:
        from .digits.cli import main
    else:
        from digits.cli import main

    # 旧脚本默认跑 15 轮。评估这份权重时也要带上 --model mlp。
    main(["train", "--model", "mlp", "--epochs", "15"] + sys.argv[1:])
