# 执行 python -m MNIST 时由这里进入。解析参数和任务分派集中在 digits.cli，供旧入口复用。
from .digits.cli import main

if __name__ == "__main__":
    main()
