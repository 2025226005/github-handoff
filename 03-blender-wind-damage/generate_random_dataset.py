"""전국 무작위 위치에서 재해 전후 영상 쌍과 피해 마스크를 생성합니다."""

import sys

from src.run import main


def generate(options):
    if not options:
        try:
            count = input("전국 무작위 촬영 위치 개수 [300]: ").strip() or "300"
        except EOFError:
            return 0
        except KeyboardInterrupt:
            return 130
        options = ["--count", count]
    return main(["dataset", "--skip-scene-errors", *options])


if __name__ == "__main__":
    sys.exit(generate(sys.argv[1:]))
