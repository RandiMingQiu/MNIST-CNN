"""旧入口，对应 python -m MNIST evaluate。"""

import sys

if __name__ == "__main__":
    if __package__:
        from .digits.cli import main
    else:
        from digits.cli import main

    # 默认评估全部测试图。加 --limit 可以只跑前几张，检查报告格式。
    main(["evaluate"] + sys.argv[1:])
