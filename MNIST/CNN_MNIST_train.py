"""兼容旧文件名。推荐在项目根目录执行 python -m MNIST train。"""

import sys

# 只有直接运行入口时才启动任务。模块方式保留包上下文，按文件路径执行时从同级目录导入。
if __name__ == "__main__":
    if __package__:
        from .digits.cli import main
    else:
        from digits.cli import main

    # 默认随机初始化 CNN。若要加载旧参数继续学习，传 --weights 指定路径，原文件保持不变。
    # 去掉 sys.argv[0] 中的脚本名，将其余参数接到本入口的预设参数之后。
    main(["train"] + sys.argv[1:])
