"""兼容旧文件名。推荐在项目根目录执行 python -m MNIST train --model mlp --epochs 15。"""

import sys

# 只有直接运行入口时才启动任务。模块方式保留包上下文，按文件路径执行时从同级目录导入。
if __name__ == "__main__":
    if __package__:
        from .digits.cli import main
    else:
        from digits.cli import main

    # 延续旧脚本的 15 轮默认值，MLP 只做像素缩放。评估生成的文件时也要指定 --model mlp。
    # 去掉 sys.argv[0] 中的脚本名，将其余参数接到本入口的预设参数之后。
    main(["train", "--model", "mlp", "--epochs", "15"] + sys.argv[1:])
