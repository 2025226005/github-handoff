"""Generate and export the 150 m Chungbuk ChangeMamba test dataset."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from augment_seoul_busan_rotations import export_pair, read_split
from export_changemamba_legacy_masks import write_legacy_mask
from generate_dataset import run_batch
from runtime import ROOT, read_json, write_json, result_json_dir


PAIR_COUNT = 50
REGION_CODE = '43'
FLIGHT_HEIGHT_M = 150
RENDER_SIZE = 1024
RAW_OUTPUT = ROOT / 'outputs' / 'datasets' / 'chungbuk_rescuenet_normal_150m_50'
TEST_OUTPUT = ROOT / 'outputs' / 'datasets' / 'changemamba_chungbuk_rescuenet_normal_150m_50'


def export_test_pair(task, staging):
    record, = export_pair(task, staging)
    folder = staging / 'test' / 'masks'
    for phase, max_label in (('pre', 1), ('post', 4)):
        stem = f"{record['name']}_{phase}_disaster"
        write_legacy_mask((folder / f'{stem}_target.png', folder / f'{stem}.png',
                           tuple(record['resolution']), max_label))
    return record


def export_test_dataset(raw, output, *, expected_pairs=None):
    if output.exists() or output.is_relative_to(raw):
        raise ValueError(f'테스트 출력 폴더가 이미 있거나 원본 안에 있습니다: {output}')
    tasks = read_split('test', 'chungbuk', raw)
    expected = PAIR_COUNT if expected_pairs is None else expected_pairs
    if len(tasks) != expected:
        raise ValueError(f'완료된 원본이 {len(tasks)}쌍입니다. {expected}쌍이 필요합니다.')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.chungbuk_test_export_', dir=output.parent) as temporary:
        work = Path(temporary).resolve()
        if work.parent != output.parent:
            raise ValueError('변환 임시 폴더가 출력 경로 밖에 있습니다.')
        staging = work / 'dataset'
        for subdir in ('images', 'masks'):
            (staging / 'test' / subdir).mkdir(parents=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            records = list(pool.map(lambda task: export_test_pair(task, staging), tasks))
        (staging / 'test_set.txt').write_text(
            ''.join(f"{record['name']}\n" for record in records), encoding='ascii')
        write_json(staging / 'manifest.json', dict(
            sources={'test': str(raw)}, pair_count=len(records),
            split_counts={'train': 0, 'val': 0, 'test': len(records)},
            training_augmentation_ccw_degrees=[],
            pre_labels={0: 'background', 1: 'building'},
            post_labels={0: 'background', 1: 'undamaged_building', 2: 'minor_building_damage',
                         3: 'major_building_or_facility_damage', 4: 'destroyed_building'},
            pairs=records,
        ))
        if output.exists():
            raise FileExistsError(f'테스트 출력 폴더가 이미 있습니다: {output}')
        staging.rename(output)


def ensure_generated(raw):
    progress_path = result_json_dir(raw) / 'progress.json'
    if not progress_path.exists():
        run_batch(raw, count=PAIR_COUNT, region_name=REGION_CODE, flight_height_m=FLIGHT_HEIGHT_M,
                  render_size=RENDER_SIZE, damage_percent=80, continue_on_scene_error=True)
        return

    state = read_json(progress_path)
    config = state['config']
    if (config.get('admin_region', {}).get('codes') != [REGION_CODE]
            or config.get('flight_height_m') != FLIGHT_HEIGHT_M
            or config.get('count') != PAIR_COUNT):
        raise ValueError(f'저장된 생성 설정이 충북 150m {PAIR_COUNT}쌍과 다릅니다: {raw}')
    manifest_path = result_json_dir(raw) / 'manifest.json'
    if (state['phase'] == 'complete' and len(state['accepted']) == PAIR_COUNT
            and manifest_path.is_file() and read_json(manifest_path).get('complete')):
        return
    run_batch(resume_dir=raw, flight_height_m=FLIGHT_HEIGHT_M, continue_on_scene_error=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan-only', action='store_true', help='실행 설정과 저장 위치를 확인합니다.')
    args = parser.parse_args(argv)
    print(f'충청북도 · 상공 {FLIGHT_HEIGHT_M}m · {RENDER_SIZE} × {RENDER_SIZE}px · 전후 {PAIR_COUNT}쌍')
    print(f'원본 생성 위치: {RAW_OUTPUT}\nChangeMamba 테스트 위치: {TEST_OUTPUT}', flush=True)
    if args.plan_only:
        return 0
    try:
        if TEST_OUTPUT.exists():
            info = read_json(TEST_OUTPUT / 'manifest.json')
            names = (TEST_OUTPUT / 'test_set.txt').read_text(encoding='ascii').splitlines()
            if (info.get('sources', {}).get('test') != str(RAW_OUTPUT)
                    or len(names) != PAIR_COUNT
                    or names != [record['name'] for record in info['pairs']]):
                raise ValueError(f'기존 테스트 폴더의 원본 경로 또는 목록이 다릅니다: {TEST_OUTPUT}')
        else:
            ensure_generated(RAW_OUTPUT)
            export_test_dataset(RAW_OUTPUT, TEST_OUTPUT)
        print(f'충북 테스트 {PAIR_COUNT}쌍 준비 완료: {TEST_OUTPUT / "test_set.txt"}', flush=True)
    except KeyboardInterrupt:
        print('중단했습니다. 같은 실행 파일을 열면 이어서 진행합니다.', file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError) as error:
        print(f'충북 테스트 데이터셋 준비 중단: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
