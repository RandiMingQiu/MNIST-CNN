"""兼容旧文件名。推荐在项目根目录执行 python -m MNIST predict --model mlp --index 12。"""

import sys

# 只有直接运行入口时才启动任务。模块方式保留包上下文，按文件路径执行时从同级目录导入。
if __name__ == "__main__":
    if __package__:
        from .digits.cli import main
    else:
        from digits.cli import main

    # 默认读取测试集下标 12。预测自己的照片时，使用 python -m MNIST predict --model mlp --image 文件名。
    # 去掉 sys.argv[0] 中的脚本名，将其余参数接到本入口的预设参数之后。
    main(["predict", "--model", "mlp", "--index", "12"] + sys.argv[1:])
