"""Export the accepted pairs from a wind-damage run for ChangeMamba."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
from runtime import result_json_dir


DATASETS = Path(__file__).resolve().parents[2] / 'outputs' / 'datasets'
DEFAULT_SOURCE = DATASETS / 'wind_damage_20261121_164457_799198'
REGION_DISTANCE_KM = 15
SPLITS = ('train', 'val', 'test')
BUILDING_REMAP = np.array([0, 2, 3, 4, 1], dtype=np.uint8)
FACILITY_ROLES = {'traffic_signal', 'streetlight', 'vehicle', 'tree'}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def distance_km(left, right):
    lat1, lat2 = math.radians(left['latitude']), math.radians(right['latitude'])
    longitude_delta = math.radians(right['longitude'] - left['longitude'])
    haversine = math.sin((lat2 - lat1) / 2) ** 2
    haversine += math.cos(lat1) * math.cos(lat2) * math.sin(longitude_delta / 2) ** 2
    return 6371.0088 * 2 * math.asin(min(1.0, math.sqrt(haversine)))


def split_regions(pairs):
    parents = list(range(len(pairs)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    distances = []
    for i, left in enumerate(pairs):
        for j in range(i):
            distance = distance_km(left, pairs[j])
            distances.append((distance, i, j))
            if distance < REGION_DISTANCE_KM:
                parents[root(i)] = root(j)

    groups = {}
    for index in range(len(pairs)):
        groups.setdefault(root(index), []).append(index)
    if len(groups) < len(SPLITS):
        raise ValueError('At least three geographically separated groups are required.')

    held_out = max(1, round(len(pairs) * 0.15))
    targets = dict(zip(SPLITS, (len(pairs) - 2 * held_out, held_out, held_out)))
    counts = dict.fromkeys(SPLITS, 0)
    selections = {}
    ordered_groups = sorted(groups.values(), key=lambda indices: (-len(indices), indices[0]))
    for number, indices in enumerate(ordered_groups, 1):
        # Reserve enough groups for the remaining empty splits.
        empty = [split for split in SPLITS if not counts[split]]
        options = empty if len(ordered_groups) - number + 1 == len(empty) else SPLITS
        split = max(options, key=lambda key: targets[key] - counts[key])
        counts[split] += len(indices)
        for index in indices:
            selections[index] = (split, number)
    separation = min(distance for distance, i, j in distances if selections[i][0] != selections[j][0])
    return selections, counts, len(groups), separation


def read_asset(source, metadata, key, mode):
    path = (source / metadata['files'][key]).resolve()
    if not path.is_relative_to(source):
        raise ValueError(f'Asset outside source directory: {path}')
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != metadata['sha256'][key]:
        raise ValueError(f'Source checksum mismatch: {path}')
    with Image.open(BytesIO(data)) as image:
        if mode == 'L' and image.mode != 'L':
            raise ValueError(f'Expected an 8-bit single-channel label: {path}')
        if mode == 'RGB' and image.mode == 'RGBA' and image.getchannel('A').getextrema() != (255, 255):
            raise ValueError(f'Cannot discard non-opaque alpha: {path}')
        return image.convert(mode)


def write_png(image, path):
    image.save(path, compress_level=3)


def share_file(source, target):
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def export_pair(source, output, pair, selection):
    split, group = selection
    stem = f"krwind-{int(pair['id']):04d}"
    metadata_path = (source / pair['metadata']).resolve()
    if not metadata_path.is_relative_to(source):
        raise ValueError(f'Metadata outside source directory: {metadata_path}')
    metadata = read_json(metadata_path)
    if metadata['id'] != pair['id'] or metadata['files'] != pair['files']:
        raise ValueError(f'Metadata does not match manifest: {metadata_path}')
    if not metadata['camera']['shared_camera_before_after']:
        raise ValueError(f'Pair does not share an orthophoto camera: {stem}')

    before = read_asset(source, metadata, 'before', 'RGB')
    after = read_asset(source, metadata, 'after', 'RGB')
    buildings = np.asarray(read_asset(source, metadata, 'mask_ids', 'L'))
    facilities = np.asarray(read_asset(source, metadata, 'street_mask_binary', 'L'))
    resolution = tuple(metadata['camera']['resolution'])
    if not (before.size == after.size == resolution and buildings.shape == facilities.shape == resolution[::-1]):
        raise ValueError(f'Inconsistent dimensions: {stem}')
    if buildings.max() >= len(BUILDING_REMAP) or not np.all((facilities == 0) | (facilities == 255)):
        raise ValueError(f'Unexpected source label value: {stem}')

    bda = output / 'building_bda' / split
    bcd = output / 'facility_bcd' / split
    for image, suffix, folder in ((before, 'pre', 'T1'), (after, 'post', 'T2')):
        image_path = bda / 'images' / f'{stem}_{suffix}_disaster.png'
        write_png(image, image_path)
        share_file(image_path, bcd / folder / f'{stem}.png')

    post_mask = BUILDING_REMAP[buildings]
    facility_mask = 3 * (facilities == 255).astype(np.uint8)
    write_png(Image.fromarray((buildings != 0).astype(np.uint8)), bda / 'masks' / f'{stem}_pre_disaster_target.png')
    write_png(Image.fromarray(post_mask), bda / 'masks' / f'{stem}_post_disaster_target.png')
    write_png(Image.fromarray(facility_mask), bcd / 'GT' / f'{stem}.png')

    objects = []
    for record in metadata['street_damage']['objects']:
        if record['role'] not in FACILITY_ROLES or not {record['before'], record['after']} <= {0, 1}:
            raise ValueError(f'Unexpected facility object annotation: {stem}, {record}')
        objects.append({**record, 'before': 3 * record['before'], 'after': 3 * record['after']})

    return {
        'name': stem,
        'source_id': pair['id'],
        'split': split,
        'region_group': group,
        'latitude': pair['latitude'],
        'longitude': pair['longitude'],
        'size_m': pair['size_m'],
        'resolution': list(resolution),
        'building_pixels': np.bincount(post_mask.ravel(), minlength=5).tolist(),
        'facility_damage_pixels': int(np.count_nonzero(facility_mask)),
    }, objects


def export_dataset(source, output, *, fixed_split=None):
    source_manifest = read_json(result_json_dir(source) / 'manifest.json')
    pairs = sorted(source_manifest['pairs'], key=lambda pair: int(pair['id']))
    if not pairs:
        raise ValueError('The source dataset has no accepted pairs.')
    if len({int(pair['id']) for pair in pairs}) != len(pairs):
        raise ValueError('Duplicate source IDs.')
    if fixed_split is None:
        selections, counts, group_count, separation = split_regions(pairs)
    else:
        if fixed_split not in SPLITS:
            raise ValueError(f'Invalid fixed split: {fixed_split}')
        selections = dict.fromkeys(range(len(pairs)), (fixed_split, 1))
        counts = dict.fromkeys(SPLITS, 0)
        counts[fixed_split] = len(pairs)
        group_count, separation = 1, None
    staging = output.with_name(output.name + '.partial')
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    staging.mkdir(parents=True, exist_ok=False)
    for split in SPLITS:
        for dataset, folders in (('building_bda', ('images', 'masks')), ('facility_bcd', ('T1', 'T2', 'GT'))):
            for folder in folders:
                (staging / dataset / split / folder).mkdir(parents=True)

    records, facility_objects = [], {}
    with ThreadPoolExecutor(max_workers=4) as executor:
        jobs = [executor.submit(export_pair, source, staging, pair, selections[index]) for index, pair in enumerate(pairs)]
        for job in jobs:
            record, objects = job.result()
            records.append(record)
            facility_objects[record['name']] = objects
            if len(records) % 50 == 0:
                print(f'Exported {len(records)}/{len(pairs)} pairs', flush=True)

    for split in SPLITS:
        names = [record['name'] for record in records if record['split'] == split]
        for dataset, extension in (('building_bda', ''), ('facility_bcd', '.png')):
            (staging / dataset / f'{split}_set.txt').write_text(
                ''.join(f'{name}{extension}\n' for name in names), encoding='ascii'
            )

    roles = sorted({record['role'] for objects in facility_objects.values() for record in objects})
    write_json(staging / 'facility_bcd' / 'object_states.json', facility_objects)
    write_json(staging / 'manifest.json', {
        'source': str(source),
        'source_run_complete': source_manifest['complete'],
        'pair_count': len(records),
        'split_counts': counts,
        'fixed_split': fixed_split,
        'admin_region': source_manifest.get('config', {}).get('admin_region'),
        'region_groups': group_count,
        'region_link_distance_km': REGION_DISTANCE_KM if fixed_split is None else None,
        'minimum_distance_between_splits_km': separation,
        'building_pre_labels': {0: 'background', 1: 'building'},
        'building_post_labels': {0: 'background', 1: 'undamaged', 2: 'minor', 3: 'major', 4: 'destroyed'},
        'facility_labels': {0: 'background_or_undamaged', 3: 'damaged'},
        'facility_annotated_roles': roles,
        'facility_raster': 'combined damage of all annotated roles',
        'pairs': records,
    })
    staging.rename(output)
    print(f'Exported {len(records)} pairs to {output} ({counts})', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--output', type=Path, default=DATASETS / 'changemamba_wind_275')
    parser.add_argument('--split', choices=SPLITS, help='Keep all pairs from this region in the chosen split.')
    args = parser.parse_args()
    export_dataset(args.source.resolve(), args.output.resolve(), fixed_split=args.split)


if __name__ == '__main__':
    main()
