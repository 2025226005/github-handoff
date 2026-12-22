"""Export Seoul training pairs with quarter-turn rotations and Busan test pairs."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from augment_changemamba_rotations import ASSETS, ROTATIONS
from export_changemamba_dataset import BUILDING_REMAP, DATASETS, read_asset, read_json, write_json, write_png
from runtime import result_json_dir


DEFAULT_SEOUL = DATASETS / 'seoul_busan_perlin_cutoff_150m' / 'seoul_train'
DEFAULT_BUSAN = DATASETS / 'busan_perlin_cutoff_150m_20'
DEFAULT_OUTPUT = DATASETS / 'changemamba_seoul_busan_150m_rot4'
RAW_FILES = ('before', 'after', 'mask_ids', 'street_mask_binary')
RECOVERY_FOLDERS = {
    'metadata': '*.json',
    'before': '*.png',
    'after': '*.png',
    'masks/ids': '*.png',
    'masks/street_binary': '*.png',
}

def recovery_folders(source):
    if result_json_dir(source) == source:
        return RECOVERY_FOLDERS
    return {'json/pairs':'*.json','images/before':'*.png','images/after':'*.png',
            'masks/ids':'*.png','masks/street_binary':'*.png'}

def read_split(split, city, source):
    json_dir=result_json_dir(source)
    manifest = read_json(json_dir / 'manifest.json')
    pairs = manifest['pairs']
    progress_file = json_dir / 'progress.json'
    if progress_file.is_file():
        progress = read_json(progress_file)
        accepted = progress['accepted']
        by_id = {pair['id']: pair for pair in accepted}
        if progress.get('config') != manifest.get('config') or any(by_id.get(pair['id']) != pair for pair in pairs):
            raise ValueError(f'Manifest and progress disagree: {source}')
        pairs = accepted
    pairs = sorted(pairs, key=lambda pair: int(pair['id']))
    if not pairs or len({int(pair['id']) for pair in pairs}) != len(pairs):
        raise ValueError(f'No accepted pairs or duplicate IDs in {source}')

    for pair in pairs:
        paths = (pair['metadata'], *(pair['files'][key] for key in RAW_FILES))
        for relative in paths:
            asset = (source / relative).resolve()
            if not asset.is_relative_to(source):
                raise ValueError(f'Asset outside source directory: {asset}')
            with asset.open('rb') as stream:
                if not stream.read(1):
                    raise ValueError(f'Empty source file: {asset}')
    return [(split, city, source, pair) for pair in pairs]


def export_pair(task, staging):
    split, city, source, pair = task
    name = f"krwind-{city}-{int(pair['id']):04d}"
    metadata = read_json(source / pair['metadata'])
    if metadata['id'] != pair['id'] or metadata['files'] != pair['files']:
        raise ValueError(f'Metadata disagrees with manifest: {name}')
    camera = metadata['camera']
    width, height = camera['resolution']
    if width != height or not camera['shared_camera_before_after']:
        raise ValueError(f'The pre/post images need a shared, square camera: {name}')

    before = read_asset(source, metadata, 'before', 'RGB')
    after = read_asset(source, metadata, 'after', 'RGB')
    building_image = read_asset(source, metadata, 'mask_ids', 'L')
    street_image = read_asset(source, metadata, 'street_mask_binary', 'L')
    if any(im.size != (width, height) for im in (before, after, building_image, street_image)):
        raise ValueError(f'Images and masks have different dimensions: {name}')
    buildings = np.asarray(building_image)
    street = np.asarray(street_image)
    if buildings.max() >= len(BUILDING_REMAP) or not np.isin(street, (0, 255)).all():
        raise ValueError(f'Unexpected mask values: {name}')
    pre_location = Image.fromarray((buildings != 0).astype(np.uint8))
    post_grades = BUILDING_REMAP[buildings]
    post_grades[street == 255] = 3
    images = (before, after, pre_location, Image.fromarray(post_grades))

    records = []
    transforms = {0: None, **ROTATIONS} if split == 'train' else {0: None}
    for angle, transform in transforms.items():
        stem = name if angle == 0 else f'{name}-r{angle:03d}'
        for (directory, suffix, _), im in zip(ASSETS, images):
            output_image = im if transform is None else im.transpose(transform)
            write_png(output_image, staging / split / directory / f'{stem}{suffix}')
        records.append(dict(
            name=stem, split=split, original_pair=name, rotation_ccw_degrees=angle,
            source_id=pair['id'], latitude=pair['latitude'], longitude=pair['longitude'],
            resolution=[width, height],
        ))
    return records


def export(seoul, busan, output, *, original_sources=None):
    if any(output == source or output.is_relative_to(source) for source in (seoul, busan)):
        raise ValueError('Choose an output directory outside the source datasets.')
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    tasks = read_split('train', 'seoul', seoul) + read_split('test', 'busan', busan)

    staging = output.with_name(output.name + '.partial')
    staging.mkdir(parents=True, exist_ok=False)
    for split in ('train', 'val', 'test'):
        for directory in ('images', 'masks'):
            (staging / split / directory).mkdir(parents=True, exist_ok=True)

    records = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for index, variants in enumerate(pool.map(lambda task: export_pair(task, staging), tasks), 1):
            records.extend(variants)
            if index % 20 == 0 or index == len(tasks):
                print(f'원본 {index}/{len(tasks)}쌍 변환 완료', flush=True)
    counts = {}
    for split in ('train', 'val', 'test'):
        names = [record['name'] for record in records if record['split'] == split]
        counts[split] = len(names)
        (staging / f'{split}_set.txt').write_text(''.join(f'{name}\n' for name in names), encoding='ascii')
    original_seoul, original_busan = original_sources or (seoul, busan)
    write_json(staging / 'manifest.json', dict(
        sources={'train': str(original_seoul), 'test': str(original_busan)},
        pair_count=len(records), split_counts=counts,
        training_augmentation_ccw_degrees=[0, *ROTATIONS], pre_labels={0: 'background', 1: 'building'},
        post_labels={0: 'background', 1: 'undamaged_building', 2: 'minor_building_damage',
                     3: 'major_building_or_facility_damage', 4: 'destroyed_building'},
        pairs=records,
    ))
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    staging.rename(output)
    print(f"저장 완료: {output}\n서울 학습 {counts['train']}쌍 · 부산 테스트 {counts['test']}쌍")


def powershell_literal(value):
    return "'" + str(value).replace("'", "''") + "'"


def copy_with_windows_admin(sources, destinations):
    system32 = Path(os.environ['SystemRoot']) / 'System32'
    powershell = system32 / 'WindowsPowerShell' / 'v1.0' / 'powershell.exe'
    robocopy = powershell_literal(system32 / 'robocopy.exe')
    icacls = powershell_literal(system32 / 'icacls.exe')
    identity = subprocess.check_output([str(system32 / 'whoami.exe'), '/user', '/fo', 'csv', '/nh'])
    sid = re.search(rb'S-1-(?:\d+-)+\d+', identity)
    if sid is None:
        raise OSError('Windows 사용자 SID를 확인할 수 없습니다.')
    grant = powershell_literal(f'*{sid.group().decode("ascii")}:M')
    commands = ["$ErrorActionPreference = 'Stop'"]
    for source, destination in zip(sources, destinations):
        for subdir, pattern in recovery_folders(source).items():
            original = powershell_literal(source / subdir)
            copied = powershell_literal(destination / subdir)
            commands.append(
                f"& {robocopy} {original} {copied} {powershell_literal(pattern)} "
                "/COPY:DAT /B /R:0 /W:0 /XJ /NJH /NJS /NP"
            )
            commands.append('if ($LASTEXITCODE -ge 8) { exit $LASTEXITCODE }')
        commands.append(f'& {icacls} {powershell_literal(destination)} /grant {grant} /T /Q')
        commands.append('if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }')
    commands.append('exit 0')
    encoded = base64.b64encode('\n'.join(commands).encode('utf-16le')).decode('ascii')
    start = (
        "$ErrorActionPreference = 'Stop'; "
        f"$copy = Start-Process -FilePath {powershell_literal(powershell)} "
        f"-ArgumentList '-NoLogo -NoProfile -NonInteractive -EncodedCommand {encoded}' "
        "-Verb RunAs -WindowStyle Hidden -Wait -PassThru; exit $copy.ExitCode"
    )
    print('Windows 관리자 승인 요청 중 · 원본의 권한은 변경하지 않고 필요한 파일을 복사합니다.', flush=True)
    process = subprocess.run([str(powershell), '-NoProfile', '-Command', start], check=False)
    if process.returncode:
        raise OSError(f'관리자 복사 실패 또는 Windows 승인 취소 (종료 코드 {process.returncode})')


def recover_and_export(seoul, busan, output):
    if os.name != 'nt':
        raise ValueError('관리자 복사 기능은 Windows에서 사용할 수 있습니다.')
    if output.exists() or output.with_name(output.name + '.partial').exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    if any(output == source or output.is_relative_to(source) for source in (seoul, busan)):
        raise ValueError('Choose an output directory outside the source datasets.')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.rotation_recovery_', dir=output.parent, ignore_cleanup_errors=True) as folder:
        staging = Path(folder).resolve()
        if staging.parent != output.parent:
            raise ValueError('Recovery staging directory is outside the output parent.')
        copies = (staging / 'seoul', staging / 'busan')
        for source, copy in zip((seoul, busan), copies):
            copy.mkdir()
            source_json=result_json_dir(source)
            copy_json=copy/source_json.relative_to(source)
            copy_json.mkdir(exist_ok=True)
            (copy_json / 'manifest.json').write_bytes((source_json / 'manifest.json').read_bytes())
            progress_file = source_json / 'progress.json'
            if progress_file.is_file():
                (copy_json / 'progress.json').write_bytes(progress_file.read_bytes())
            for subdir in recovery_folders(source):
                (copy / subdir).mkdir(parents=True, exist_ok=True)
        copy_with_windows_admin((seoul, busan), copies)
        export(*copies, output, original_sources=(seoul, busan))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seoul', type=Path, default=DEFAULT_SEOUL)
    parser.add_argument('--busan', type=Path, default=DEFAULT_BUSAN)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--recover', action='store_true',
                        help='Windows 관리자 승인을 받아 임시 복사본에서 증강합니다.')
    args = parser.parse_args(argv)
    try:
        operation = recover_and_export if args.recover else export
        operation(args.seoul.resolve(), args.busan.resolve(), args.output.resolve())
    except PermissionError as error:
        parser.exit(1, f'원본 또는 출력 파일 읽기·쓰기 권한 오류: {error.filename or error}\n')
    except (OSError, ValueError) as error:
        parser.exit(1, f'회전 증강 중단: {error}\n')


if __name__ == '__main__':
    main()
