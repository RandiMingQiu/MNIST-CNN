"""兼容旧文件名。推荐在项目根目录执行 python -m MNIST camera --mode capture。"""

import sys

# 只有直接运行入口时才启动任务。模块方式保留包上下文，按文件路径执行时从同级目录导入。
if __name__ == "__main__":
    if __package__:
        from .digits.cli import main
    else:
        from digits.cli import main

    # 按数字键将预处理后的图片保存到对应类别目录。--samples 可把训练和留出样本分开保存。
    # 去掉 sys.argv[0] 中的脚本名，将其余参数接到本入口的预设参数之后。
    main(["camera", "--mode", "capture"] + sys.argv[1:])
