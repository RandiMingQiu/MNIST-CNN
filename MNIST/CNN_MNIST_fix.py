"""兼容旧文件名。推荐在项目根目录执行 python -m MNIST finetune --model pro。"""

import sys

# 只有直接运行入口时才启动任务。模块方式保留包上下文，按文件路径执行时从同级目录导入。
if __name__ == "__main__":
    if __package__:
        from .digits.cli import main
    else:
        from digits.cli import main

    # 沿用旧版微调权重 pro。新采的图片需用 --samples 指向数字目录的父目录，结果另存为 last.pth。
    # 去掉 sys.argv[0] 中的脚本名，将其余参数接到本入口的预设参数之后。
    main(["finetune", "--model", "pro"] + sys.argv[1:])
