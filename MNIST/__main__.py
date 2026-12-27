# python -m MNIST 和旧脚本共用同一个命令行解析器。
from .digits.cli import main

if __name__ == "__main__":
    main()
