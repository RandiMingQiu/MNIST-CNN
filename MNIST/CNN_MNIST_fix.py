"""旧入口，对应 python -m MNIST finetune --model pro。"""

import sys

if __name__ == "__main__":
    if __package__:
        from .digits.cli import main
    else:
        from digits.cli import main

    # 从 pro 继续微调。新样本用 --samples 指定，结果保存在实验目录的 last.pth。
    main(["finetune", "--model", "pro"] + sys.argv[1:])
