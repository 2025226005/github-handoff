"""인수인계 폴더에 Python 가상환경과 라이브러리를 설치합니다."""

import sys

from src.run import main


if __name__ == "__main__":
    sys.exit(main(["setup", *sys.argv[1:]]))
