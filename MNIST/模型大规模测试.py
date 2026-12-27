"""兼容旧文件名。推荐在项目根目录执行 python -m MNIST evaluate。"""

import sys

# 只有直接运行入口时才启动任务。模块方式保留包上下文，按文件路径执行时从同级目录导入。
if __name__ == "__main__":
    if __package__:
        from .digits.cli import main
    else:
        from digits.cli import main

    # 一次评估一份权重，默认使用完整官方测试集。用 --limit 调试时，报告仅统计实际取出的样本。
    # 去掉 sys.argv[0] 中的脚本名，将其余参数接到本入口的预设参数之后。
    main(["evaluate"] + sys.argv[1:])
