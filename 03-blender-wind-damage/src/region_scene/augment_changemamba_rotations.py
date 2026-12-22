"""Materialize lossless quarter-turn augmentation for the ChangeMamba training split."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil

from PIL import Image

from export_changemamba_dataset import DATASETS, SPLITS, read_json, write_json, write_png


ROTATIONS = {
    90: Image.Transpose.ROTATE_90,
    180: Image.Transpose.ROTATE_180,
    270: Image.Transpose.ROTATE_270,
}
ASSETS = (
    ('images', '_pre_disaster.png', 'RGB'),
    ('images', '_post_disaster.png', 'RGB'),
    ('masks', '_pre_disaster_target.png', 'L'),
    ('masks', '_post_disaster_target.png', 'L'),
)


def augment_pair(source, target, record):
    name, split = record['name'], record['split']
    augmented = {**record, 'original_pair': name, 'rotation_ccw_degrees': 0}
    variants = [augmented]
    if split == 'train':
        variants.extend({**augmented, 'name': f'{name}-r{angle:03d}', 'rotation_ccw_degrees': angle}
                        for angle in ROTATIONS)

    for directory, suffix, mode in ASSETS:
        original = source / split / directory / f'{name}{suffix}'
        destination = target / split / directory
        shutil.copyfile(original, destination / original.name)
        if split != 'train':
            continue
        with Image.open(original) as image:
            if image.mode != mode or image.size != tuple(record['resolution']) or image.width != image.height:
                raise ValueError(f'Unexpected mode or dimensions for quarter-turn augmentation: {original}')
            for variant in variants[1:]:
                rotation = ROTATIONS[variant['rotation_ccw_degrees']]
                write_png(image.transpose(rotation), destination / f"{variant['name']}{suffix}")
    return variants


def export_rotations(source, output):
    manifest = read_json(source / 'manifest.json')
    if output.exists() or output.is_relative_to(source):
        raise ValueError(f'Choose a new output directory outside the source: {output}')
    records = manifest['pairs']
    if 'training_augmentation_ccw_degrees' in manifest:
        raise ValueError('Use the unaugmented dataset as the source.')
    original_names = {r['name'] for r in records}
    if len(records) != manifest['pair_count'] or len(original_names) != len(records):
        raise ValueError('Invalid source pair count or duplicate names.')
    if any(Path(r['name']).name != r['name'] or r['split'] not in SPLITS for r in records):
        raise ValueError('Invalid source pair names or splits.')
    train = [r['name'] for r in records if r['split'] == 'train']
    rotated_names = {f'{name}-r{angle:03d}' for name in train for angle in ROTATIONS}
    if original_names & rotated_names:
        raise ValueError('Rotated pair names collide with original names.')

    staging = output.with_name(output.name + '.partial')
    staging.mkdir(parents=True, exist_ok=False)
    for split in SPLITS:
        prior = (source / f'{split}_set.txt').read_text(encoding='ascii').splitlines()
        expected = [r['name'] for r in records if r['split'] == split]
        if prior != expected or len(prior) != manifest['split_counts'][split]:
            raise ValueError(f'Split list disagrees with manifest: {split}')
        for folder in ('images', 'masks'):
            (staging / split / folder).mkdir(parents=True)

    augmented = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = pool.map(lambda record: augment_pair(source, staging, record), records)
        for index, variants in enumerate(jobs, 1):
            augmented.extend(variants)
            if index % 50 == 0:
                print(f'Processed {index}/{len(records)} source pairs', flush=True)

    counts = {}
    for split in SPLITS:
        names = [r['name'] for r in augmented if r['split'] == split]
        counts[split] = len(names)
        (staging / f'{split}_set.txt').write_text(''.join(f'{name}\n' for name in names), encoding='ascii')
    shutil.copyfile(source / 'facility_object_states.json', staging / 'facility_object_states.json')
    write_json(staging / 'manifest.json', {
        **manifest,
        'parent_dataset': str(source),
        'pair_count': len(augmented),
        'split_counts': counts,
        'original_split_counts': manifest['split_counts'],
        'training_augmentation_ccw_degrees': [0, *ROTATIONS],
        'facility_object_states_key': 'original_pair',
        'facility_damage_pixels': sum(r['facility_damage_pixels'] for r in augmented),
        'facility_building_overlap_pixels': sum(r['facility_building_overlap_pixels'] for r in augmented),
        'pairs': augmented,
    })
    instructions = (source / '사용법.txt').read_text(encoding='utf-8')
    (staging / '사용법.txt').write_text(
        f"학습 {counts['train']}쌍 · 검증 {counts['val']}쌍 · 테스트 {counts['test']}쌍\n"
        '학습 원본에 반시계 90°·180°·270°의 전후 영상·마스크를 추가했습니다.\n'
        'train_set.txt는 원본과 회전본을 모두 포함합니다. val과 test는 원본과 동일합니다.\n'
        '시설물 객체 좌표는 원본의 지도 좌표이며 manifest.json의 original_pair로 조회합니다.\n\n'
        + instructions, encoding='utf-8',
    )
    staging.rename(output)
    print(f'Exported {counts} to {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=DATASETS / 'changemamba_wind_combined_275')
    parser.add_argument('--output', type=Path, default=DATASETS / 'changemamba_wind_combined_rot4')
    args = parser.parse_args()
    export_rotations(args.source.resolve(), args.output.resolve())


if __name__ == '__main__':
    main()
