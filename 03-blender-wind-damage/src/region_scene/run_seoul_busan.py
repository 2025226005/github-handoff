"""Generate Seoul and Busan at 150 m, then repeat at 250 m."""

import argparse
from collections import Counter
from pathlib import Path
import sys
import time

from generate_dataset import BatchBusyError, batch_lock, run_batch
from runtime import ROOT, read_json, write_json, result_json_dir


OUTPUT = ROOT / 'outputs/datasets/seoul_busan_150m'
REGIONS = (('서울', 'seoul_train'), ('부산', 'busan_test'))
FOLLOWUP_HEIGHT_M = 250
FOLLOWUP_TERRAIN_SIZE_M = 360
WAIT_INTERVAL_SECONDS = 15
PAIR_LIMITS = {'서울': 250, '부산': 100}


def region_status(folder):
    progress = result_json_dir(folder) / 'progress.json'
    if not progress.is_file():
        return {'phase': 'waiting', 'pairs': 0, 'skipped_errors': 0}
    data = read_json(progress)
    counts = Counter(entry['status'] for entry in data['attempts'])
    return dict(phase=data['phase'], pairs=len(data['accepted']),
                skipped_errors=counts['skipped_scene_error'],
                processed=sum(n for status, n in counts.items() if status not in ('pending', 'building')),
                candidates=data['config']['grid_candidates'],
                pair_limit=data['config'].get('scene_limit'), folder=str(folder))


def run_campaign(output, height=150):
    output.mkdir(parents=True, exist_ok=True)
    status_file = output / 'campaign_status.json'
    with batch_lock(output):
        regions = {name:region_status(output/folder) for name,folder in REGIONS}
        status = dict(phase='running', flight_height_m=height, active_region=None, regions=regions)
        print(f'{height}m 서울·부산 데이터셋 저장 폴더: {output}', flush=True)
        separate_altitude = height == FOLLOWUP_HEIGHT_M
        registry = output if separate_altitude else None
        for name, folder in REGIONS:
            target = output / folder
            limit = PAIR_LIMITS[name]
            manifest = result_json_dir(target) / 'manifest.json'
            if regions[name]['phase']=='complete' and manifest.is_file() and read_json(manifest).get('complete'):
                continue
            status['active_region'] = name
            write_json(status_file, status)
            print(f'\n{name} 데이터셋 처리 중 · {target}', flush=True)
            try:
                if (result_json_dir(target) / 'progress.json').is_file():
                    run_batch(resume_dir=target, flight_height_m=height, continue_on_scene_error=True,
                              registry_folder=registry, scene_limit=limit)
                else:
                    run_batch(target, count=None, region_name=name, flight_height_m=height,
                              size_m=FOLLOWUP_TERRAIN_SIZE_M if separate_altitude else None,
                              continue_on_scene_error=True, registry_folder=registry, scene_limit=limit)
                regions[name] = region_status(target)
            except KeyboardInterrupt:
                regions[name] = region_status(target)
                status['phase'] = 'interrupted'
                write_json(status_file, status)
                return 130
            except Exception as error:
                regions[name] = region_status(target)
                regions[name].update(phase='failed', error_type=type(error).__name__, error=str(error)[:600])
                print(f'{name} 지역 처리 중단 · {error}', file=sys.stderr, flush=True)
            write_json(status_file, status)
        status['active_region'] = None
        failed = any(region['phase']!='complete' for region in regions.values())
        status['phase'] = 'incomplete' if failed else 'complete'
        write_json(status_file, status)
        print(' · '.join(f'{name} {region["pairs"]:,}쌍 ({region["phase"]})' for name, region in regions.items()), flush=True)
        return int(failed)


def run_sequence(output, next_output):
    queue = next_output / '_queue'
    queue.mkdir(parents=True, exist_ok=True)
    queue_status = next_output / 'queue_status.json'
    schedule = dict(phase='waiting_for_150m', prerequisite=str(output), target=str(next_output),
                    flight_height_m=FOLLOWUP_HEIGHT_M, pair_limits=PAIR_LIMITS)
    with batch_lock(queue):
        write_json(queue_status, schedule)
        print('250m 후속 작업 등록 · 150m 서울·부산 완료 후 자동 시작', flush=True)
        try:
            while True:
                try:
                    result = run_campaign(output)
                    break
                except BatchBusyError:
                    time.sleep(WAIT_INTERVAL_SECONDS)
            if result:
                write_json(queue_status, {**schedule, 'phase': 'waiting_for_150m_resume'})
                return result
            write_json(queue_status, {**schedule, 'phase': 'running_250m'})
            result = run_campaign(next_output, height=FOLLOWUP_HEIGHT_M)
            write_json(queue_status, {**schedule, 'phase': 'complete' if not result else 'waiting_for_250m_resume'})
            return result
        except KeyboardInterrupt:
            write_json(queue_status, {**schedule, 'phase': 'interrupted'})
            return 130


def print_status(output, next_output):
    for height, path in ((150, output), (FOLLOWUP_HEIGHT_M, next_output)):
        for name, folder in REGIONS:
            region = region_status(path/folder)
            if 'candidates' not in region:
                print(f'{height}m {name} · 대기 · 최대 {PAIR_LIMITS[name]:,}쌍')
                continue
            limit = f'/{region["pair_limit"]:,}' if region['pair_limit'] else ''
            print(f'{height}m {name} · {region["phase"]} · 후보 {region["processed"]:,}곳 확인'
                  f' · 저장 {region["pairs"]:,}{limit}쌍 · 오류로 건너뜀 {region["skipped_errors"]:,}곳')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--status', action='store_true', help='현재 진행 건수만 조회합니다.')
    args = parser.parse_args()
    output = args.output.resolve()
    next_output = output.with_name(output.name.removesuffix('_150m') + '_250m')
    if args.status:
        print_status(output, next_output)
        return 0
    try:
        return run_sequence(output, next_output)
    except BatchBusyError:
        print('서울·부산 데이터셋이 이미 생성 중입니다. 현재 진행 상황입니다.', flush=True)
        print_status(output, next_output)
        return 0


if __name__ == '__main__':
    raise SystemExit(main())
