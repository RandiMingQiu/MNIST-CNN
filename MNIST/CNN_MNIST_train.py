"""旧入口，对应 python -m MNIST train。"""

import sys

if __name__ == "__main__":
    if __package__:
        from .digits.cli import main
    else:
        from digits.cli import main

    # 默认从头训练。要沿用旧参数，加 --weights，训练结果会另存一份。
    main(["train"] + sys.argv[1:])
