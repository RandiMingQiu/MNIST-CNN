"""旧入口，对应 python -m MNIST camera --mode preview。"""

import sys

if __name__ == "__main__":
    if __package__:
        from .digits.cli import main
    else:
        from digits.cli import main

    # 预览只打开相机和窗口，不读模型文件。
    main(["camera", "--mode", "preview"] + sys.argv[1:])
