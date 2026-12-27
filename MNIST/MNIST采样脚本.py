"""兼容旧文件名。推荐在项目根目录执行 python -m MNIST camera --mode capture。"""

import sys

if __name__ == "__main__":
    if __package__:
        from .digits.cli import main
    else:
        from digits.cli import main

    main(["camera", "--mode", "capture"] + sys.argv[1:])
