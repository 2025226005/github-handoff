"""강풍 피해 시뮬레이션 인수인계용 실행기."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import venv


SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parent
VENV = ROOT / ".venv"
VENV_PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
PYTHON_VERSION = (3, 12)
SCRIPTS = {
    "coordinate": "region_scene/generate_coordinate_pair.py",
    "dataset": "region_scene/generate_dataset.py",
    "check": "Check_Handoff.py",
    "seoul-busan": "region_scene/run_seoul_busan.py",
    "chungbuk": "region_scene/run_chungbuk_test.py",
}
MENU = (
    ("coordinate", "위도·경도를 입력해 한 곳 생성"),
    ("dataset", "무작위 또는 지역별 데이터셋 생성"),
    ("resume", "중단된 데이터셋 이어서 생성"),
    ("check", "인수인계 자료 및 Blender 검사"),
    ("seoul-busan", "서울·부산 데이터셋 생성"),
    ("chungbuk", "충북 테스트 데이터셋 생성"),
    ("setup", "Python 가상환경 및 라이브러리 설치"),
)


def setup():
    if sys.version_info[:2] != PYTHON_VERSION:
        raise RuntimeError("Python 3.12로 setup_python.py를 실행하세요.")
    if VENV_PYTHON.is_file():
        result = subprocess.run(
            [str(VENV_PYTHON), "-c", "import sys; sys.exit(sys.version_info[:2] != " + repr(PYTHON_VERSION) + ")"],
            cwd=ROOT,
            check=False,
        )
        if result.returncode:
            raise RuntimeError("기존 .venv를 다른 이름으로 옮긴 후 setup_python.py를 다시 실행하세요.")
    else:
        venv.EnvBuilder(with_pip=True).create(VENV)
    result = subprocess.run(
        [str(VENV_PYTHON), "-X", "utf8", "-m", "pip", "install", "-r", str(SOURCE / "requirements.txt")],
        cwd=ROOT,
        check=False,
    )
    if result.returncode == 0:
        print(f"Python 환경 설치 완료 · {VENV_PYTHON}")
    return result.returncode


def choose_task():
    print("강풍 피해 시뮬레이션")
    for number, (_, label) in enumerate(MENU, 1):
        print(f" {number}. {label}")
    print(" 0. 종료")
    while True:
        choice = input("작업 번호: ").strip()
        if choice in ("", "0"):
            return None, []
        if choice in {str(number) for number in range(1, len(MENU) + 1)}:
            break
        print("메뉴에 있는 번호를 입력하세요.")

    command = MENU[int(choice) - 1][0]
    if command == "resume":
        folder = input("이어서 실행할 데이터셋 폴더: ").strip().strip('"')
        return ("dataset", ["--resume", folder]) if folder else (None, [])
    if command == "dataset":
        count = input("촬영 위치 개수 [300]: ").strip() or "300"
        region = input("행정구역 이름 또는 코드 [Enter: 전국 무작위]: ").strip()
        options = ["--count", count, "--skip-scene-errors"]
        if region:
            options.extend(["--region", region])
        return command, options
    if command == "coordinate":
        size = input("지형 생성 범위(m) [500]: ").strip() or "500"
        return command, ["--size", size]
    return command, []


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="옵션 없이 실행하면 작업 메뉴를 엽니다. setup 환경 설치 · coordinate 좌표 한 곳 · dataset 데이터셋 생성·재개 · "
        "check 인수인계 검사 · seoul-busan 서울·부산 · chungbuk 충북",
    )
    parser.add_argument("command", nargs="?", choices=("setup", *SCRIPTS))
    parser.add_argument("options", nargs=argparse.REMAINDER, metavar="옵션")
    args = parser.parse_args(argv)

    try:
        command, options = (args.command, args.options) if args.command else choose_task()
        if command is None:
            return 0
        if command == "setup":
            if options in (["-h"], ["--help"]):
                print("Python 3.12로 .venv를 만들고 requirements.txt를 설치합니다.")
                return 0
            if options:
                parser.error("setup에는 별도 옵션이 없습니다.")
            return setup()

        if VENV_PYTHON.is_file():
            python = VENV_PYTHON
        elif sys.prefix != sys.base_prefix and sys.version_info[:2] == PYTHON_VERSION:
            python = Path(sys.executable)
        else:
            raise RuntimeError("Python 환경이 없습니다. Python 3.12로 setup_python.py를 먼저 실행하세요.")

        return subprocess.run(
            [str(python), "-X", "utf8", str(SOURCE / SCRIPTS[command]), *options],
            cwd=ROOT,
            check=False,
        ).returncode
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"실행 오류 · {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    except EOFError:
        return 0


if __name__ == "__main__":
    sys.exit(main())
