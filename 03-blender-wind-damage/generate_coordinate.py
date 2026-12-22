"""입력한 위도·경도 한 곳의 재해 전후 영상과 마스크를 생성합니다."""

import sys

from src.run import main


if __name__ == "__main__":
    sys.exit(main(["coordinate", *sys.argv[1:]]))
