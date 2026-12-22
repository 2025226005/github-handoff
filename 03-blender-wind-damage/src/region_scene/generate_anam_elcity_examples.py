"""Generate two aligned before/after examples using the coordinate pipeline."""

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ROOT / 'outputs' / 'coordinate_damage' / 'anam_elcity_examples'
SITES = (
    ('seoul_anam', '서울 안암 참살이길', 37.5853665, 127.0292712),
    ('busan_elcity', '부산 엘시티 인근', 35.1609, 129.1706),
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan-only', action='store_true', help='촬영 좌표와 설정만 확인합니다.')
    parser.add_argument('--seed', type=int, default=42, help='피해 배치의 재현용 시드')
    args = parser.parse_args(argv)

    size_m, render_size, damage_percent = 230, 1024, 80
    print(f'수직 정사투영 · {size_m}m × {size_m}m · {render_size} × {render_size}px · 저층 피해 {damage_percent}% · seed {args.seed}')
    for folder, name, lat, lon in SITES:
        print(f'{name} · {lat:.7f}, {lon:.7f} · {folder}', flush=True)
    if args.plan_only:
        print(f'저장 위치: {OUTPUT_ROOT}')
        return 0

    from generate_coordinate_pair import DEFAULT_INPUTS, generate_pair

    output = OUTPUT_ROOT / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True, exist_ok=False)
    print(f'이번 작업의 저장 위치: {output}', flush=True)
    failures = []
    for folder, name, lat, lon in SITES:
        print(f'\n{name} 생성 중', flush=True)
        try:
            result = generate_pair(
                lat, lon, size_m=size_m, output_dir=output / folder,
                render_size=render_size, seed=args.seed, damage_percent=damage_percent,
                map_data=DEFAULT_INPUTS,
            )
        except Exception as error:
            failures.append(name)
            print(f'{name} 생성 실패: {error}', file=sys.stderr, flush=True)
        else:
            print(f'{name} 결과: {result / "report.html"}', flush=True)

    print(f'\n저장 위치: {output}')
    if failures:
        print('생성 실패 지역: ' + ', '.join(failures), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
