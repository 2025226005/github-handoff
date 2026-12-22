"""Check packaged inputs and optionally render the included offline example."""

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
from tempfile import mkdtemp


CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
SCENE = CODE / 'region_scene'
sys.path.insert(0, str(SCENE))

from generate_coordinate_pair import package_pair
from make_map3d import find_blender
from model_geometry import library
from package_region import package
from runtime import MATCH, TEXTURES, read_json, write_json
from road_boundary_index import road_archives


def check_databases(all_textures):
    queries = {
        'title_register.sqlite3': 'SELECT 1 FROM titles LIMIT 1',
        'model_catalog.sqlite3': 'SELECT 1 FROM tiles LIMIT 1',
        'model_metadata.sqlite3': 'SELECT 1 FROM models LIMIT 1',
        'national_matches.sqlite3': 'SELECT 1 FROM state LIMIT 1',
    }
    for name, sql in queries.items():
        with closing(sqlite3.connect((MATCH / name).as_uri() + '?mode=ro', uri=True)) as database:
            database.execute(sql).fetchone()

    with closing(sqlite3.connect((TEXTURES / 'download.sqlite3').as_uri() + '?mode=ro', uri=True)) as index:
        count, size = index.execute('SELECT COUNT(*), SUM(bytes) FROM texture_assets').fetchone()
        if not count:
            raise RuntimeError('텍스처 인덱스가 비어 있습니다.')
        sql = 'SELECT path, bytes FROM texture_assets'
        actual_sizes = None
        if all_textures:
            actual_sizes = {}
            for bucket in (TEXTURES / 'textures').iterdir():
                if bucket.is_dir():
                    with os.scandir(bucket) as files:
                        for file in files:
                            if file.is_file():
                                actual_sizes[f'textures/{bucket.name}/{file.name}'] = file.stat().st_size
        else:
            sql += ' LIMIT 64'
        checked = 0
        for relative, expected_size in index.execute(sql):
            if actual_sizes is not None:
                size_on_disk = actual_sizes.get(relative.replace('\\', '/'))
            else:
                texture = TEXTURES / relative.replace('\\', '/')
                size_on_disk = texture.stat().st_size if texture.is_file() else None
            if size_on_disk != expected_size:
                raise RuntimeError(f'텍스처 파일 누락 또는 크기 불일치: {relative}')
            checked += 1
    print(f'건물 DB 4개와 텍스처 DB 확인 · 텍스처 {checked:,}/{count:,}개 확인 · 목록 크기 {size / 2**30:.2f} GiB')


def check_training_files(name, stages):
    dataset = ROOT / 'data/datasets' / name
    for stage in stages:
        names = (dataset / f'{stage}_set.txt').read_text(encoding='utf-8-sig').splitlines()
        names = [name.strip() for name in names if name.strip()]
        if not names:
            raise RuntimeError(f'{stage} 목록이 비어 있습니다.')
        for name in names:
            for phase in ('pre', 'post'):
                stem = f'{name}_{phase}_disaster'
                for file in (dataset / stage / 'images' / f'{stem}.png',
                             dataset / stage / 'masks' / f'{stem}_target.png'):
                    if not file.is_file():
                        raise FileNotFoundError(file)
        print(f'{dataset.name} {stage} · {len(names):,}쌍 확인')


def render_sample(blender):
    fixture = ROOT / 'outputs/examples/rendered'
    base = ROOT / 'log' / 'validation'
    base.mkdir(parents=True, exist_ok=True)
    out = Path(mkdtemp(dir=base, prefix='handoff_'))
    plan = read_json(fixture / 'scene_plan.json')
    plan['output'] = str(out)
    image = plan['prepared']['background']['image']
    plan['prepared']['background']['image'] = str(fixture / image)
    plan_file = out / 'scene_plan.json'
    plan_file.write_text(json.dumps(plan, ensure_ascii=False), encoding='utf-8')
    with (out / 'blender.log').open('w', encoding='utf-8') as log:
        result = subprocess.run([blender, '--background', '-t', '8', '--python-exit-code', '1',
                                 '--python', str(SCENE / 'build_scene.py'), '--', '--plan', str(plan_file)],
                                stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'Blender 검증 실패: {out / "blender.log"}')
    write_json(out/'building_records.json',plan['prepared']['buildings'])
    package(out, dataset_mode=True)
    lat, lon = reversed(plan['prepared']['origin_wgs84'])
    damage_plan = plan['options']['damage_plan']
    total = len(plan['prepared']['buildings'])
    metadata = package_pair(out, lat, lon, plan['prepared']['extent_m'], plan['options']['seed'], 'fixture',
                            damage_plan, total, 100 * len(damage_plan) / total, layout={}, distance_report=None)
    if not all((out/path).is_file() for path in metadata['files'].values()):
        raise RuntimeError(f'검증 결과의 이미지, 마스크, JSON 경로가 실제 파일과 일치하지 않습니다: {out}')
    print(f'전후 렌더·마스크·Blender 저장 확인 · {out}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--render', action='store_true', help='포함된 예시를 오프라인에서 재렌더링합니다.')
    parser.add_argument('--all-textures', action='store_true', help='텍스처 파일 전부의 존재와 크기를 확인합니다.')
    args = parser.parse_args()
    blender = find_blender()
    library()
    if not shutil.which('node'):
        raise RuntimeError('KTX2 텍스처를 읽을 Node.js를 PATH에 설치하세요.')
    road_archives()
    check_databases(args.all_textures)
    check_training_files('bl', ('train', 'val', 'test'))
    check_training_files('changemamba_seoul_busan_150m_rot4', ('train', 'test'))
    check_training_files('changemamba_chungbuk_test_150m_19', ('test',))
    if args.render:
        render_sample(blender)
    print('인수인계 폴더 검사 완료')


if __name__ == '__main__':
    main()
