"""旧入口，对应 python -m MNIST predict --model mlp --index 12。"""

import sys

if __name__ == "__main__":
    if __package__:
        from .digits.cli import main
    else:
        from digits.cli import main

    # 这里已经传了 --index。要换成照片，改用 python -m MNIST predict --model mlp --image 文件名。
    main(["predict", "--model", "mlp", "--index", "12"] + sys.argv[1:])
