"""WGS84 좌표 → 1.1km 정사 3D 모델. See MAP3D_README.md."""
import argparse
import importlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / '.runtime'))

def validate(latitude, longitude, size_m, render_size):
    if not all(math.isfinite(v) for v in (latitude, longitude, size_m)):
        raise ValueError('좌표와 크기는 유한한 숫자여야 합니다.')
    if not (33 <= latitude <= 39 and 124 <= longitude <= 132):
        raise ValueError('대한민국 지역의 WGS84 위도(33~39), 경도(124~132)를 입력하세요. 위도/경도 순서를 확인하세요.')
    if not 200 <= size_m <= 2000 or size_m != int(size_m):
        raise ValueError('제작 폭은 200~2000m의 정수로 입력하세요.')
    if not 256 <= render_size <= 4096:
        raise ValueError('렌더 크기는 256~4096px로 입력하세요.')

def metres_per_degree(latitude):
    # Local WGS84 tangent-plane scale; adequate for the <=2km graphical scene.
    angle = math.radians(latitude)
    a, e2 = 6378137.0, 6.6943799901413165e-3
    den = 1-e2*math.sin(angle)**2
    return [math.pi/180*a/math.sqrt(den)*math.cos(angle),
            math.pi/180*a*(1-e2)/den**1.5]

def find_blender(explicit=None):
    candidate = explicit or os.environ.get('BLENDER_EXECUTABLE') or shutil.which('blender')
    if candidate:
        resolved = shutil.which(candidate) or (str(Path(candidate).resolve()) if Path(candidate).is_file() else None)
        if resolved:
            return resolved
        raise ValueError('지정한 Blender 실행 파일을 찾을 수 없습니다.')
    if os.name == 'nt':
        base = Path(os.environ.get('PROGRAMFILES', 'C:/Program Files')) / 'Blender Foundation'
        candidates = sorted(base.glob('Blender */blender.exe'), reverse=True)
        if candidates:
            return str(candidates[0])
    raise ValueError('Blender를 찾을 수 없습니다. PATH에 등록하거나 BLENDER_EXECUTABLE을 지정하세요.')

def preflight():
    for module in ('numpy', 'scipy', 'PIL', 'shapely', 'cv2', 'rasterio'):
        try:
            importlib.import_module(module)
        except ImportError:
            raise ValueError('필수 라이브러리가 없습니다. python -m pip install -r requirements-map3d.txt 를 실행하세요.') from None
    try:
        from shapely import constrained_delaunay_triangles  # Requires Shapely >=2.1.
    except ImportError:
        raise ValueError('Shapely 2.1 이상이 필요합니다. requirements-map3d.txt로 설치하세요.') from None

def new_output(path, latitude, longitude):
    if path is None:
        path = ROOT / 'output/auto' / f'{latitude:.6f}_{longitude:.6f}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    path = Path(path).resolve()
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError('출력 폴더가 비어 있지 않습니다. 기존 결과 보존을 위해 새 폴더를 지정하세요.')
    path.mkdir(parents=True, exist_ok=True)
    return path

def generate_model(latitude, longitude, size_m=1100, output_dir=None, key_file=None,
                   blender=None, render_size=2048, greenhouses='auto', structure_mode='original'):
    """Return the completed output directory. Failures leave error_report.json.

    latitude/longitude: WGS84 degrees; size_m: square camera width in metres.
    No original source files or existing output folders are overwritten.
    """
    validate(latitude, longitude, size_m, render_size)
    if greenhouses not in ('auto', 'off'):
        raise ValueError('greenhouses는 auto 또는 off여야 합니다.')
    if structure_mode not in ('original','all_greenhouses'):
        raise ValueError('알 수 없는 구조물 제작 방식입니다.')
    preflight()
    from map3d_sources import read_key, acquire, prepare_terrain
    key, blender_path = read_key(key_file), find_blender(blender)
    out = new_output(output_dir, latitude, longitude)
    half = size_m/2+100  # margin outside the fixed 1.1km view
    config = dict(latitude=latitude, longitude=longitude, size_m=size_m,
                  extent_local_m=[-half,-half,half,half], metres_per_degree=metres_per_degree(latitude),
                  output_dir=str(out), render_size=render_size, samples=48,
                  greenhouses=greenhouses, structure_mode=structure_mode, coordinate_system='WGS84 EPSG:4326',
                  x_axis='east', y_axis='north', z_unit='metres')
    config_path = out / 'run_config.json'
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf8')
    environment = os.environ.copy()
    environment.update(MAP3D_CONFIG=str(config_path), PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
    stage = '시작'
    def progress(name, done=False):
        nonlocal stage
        stage = name
        print(name, flush=True)
        (out / 'progress.json').write_text(json.dumps(dict(stage=name, complete=done, updated=datetime.now().isoformat()),
                                                        ensure_ascii=False, indent=2), encoding='utf8')
    def run(script, is_blender=False, args=()):
        if is_blender:
            command = [blender_path, '--background', '--python-exit-code', '1', '--python', str(ROOT/script)]
        else:
            command = [sys.executable, '-X', 'utf8', str(ROOT/script), *args]
        with (out / (Path(script).stem+'.log')).open('w', encoding='utf8') as log:
            result = subprocess.run(command, env=environment, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'{script} 실행 실패. 해당 .log 파일을 확인하세요.')
    try:
        progress('1/6 지도·건물·지형 자료 수집')
        acquire(config, key)
        progress('2/6 지형 좌표 정렬')
        prepare_terrain(config)
        progress('3/6 비닐하우스 반복 지붕 검토')
        run('map3d_greenhouses.py')
        progress('4/6 지형·건물 메시 준비')
        run('prepare_new_site_model.py')
        if structure_mode=='all_greenhouses':
            from greenhouse_editor_project import prepare_project
            prepare_project(out,out)
            progress('5/6 전체 구조물 비닐하우스 제작')
            run('build_greenhouse_editor_scene.py',True)
            progress('6/6 피해 편집 모델 재열기 검증')
            run('verify_greenhouse_editor_scene.py',True)
            (out/'RESULT.txt').write_text('model.blend / model.glb: 전체 구조물을 비닐하우스로 가정한 3D 모델\n피해 편집기에서 비율·개수·클릭 선택으로 피해를 적용하세요.\n높이와 골격 변위는 가정값이며 실제 시설 분류를 뜻하지 않습니다.\n',encoding='utf8')
            progress('완료',True)
            return out
        progress('5/6 Blender 모델·고정 배경·정사 렌더 생성')
        run('build_new_site_scene.py', True)
        progress('6/6 저장 모델 재열기 검증')
        run('verify_new_site_scene.py', True)
        manifest = json.loads((out/'model_manifest.json').read_text(encoding='utf8'))
        warnings = manifest['observed_issues']
        (out/'RESULT.txt').write_text(
            f'중심: 위도 {latitude}, 경도 {longitude}\n화면 폭: {size_m} × {size_m}m\n'
            'model.blend: 지형 + 건물 / background.blend: 건물을 뺀 고정 배경\n'
            'orthographic.png: 북쪽이 위인 수직 정사 렌더\n'
            'detail.png: 중심부 확대 / geometry.png: 입체 형상 / background.png: 배경\n\n'
            '주의: 층수 기반 추정 높이, 약 30m DSM 지형, 사진에서 추정한 수목·비닐하우스입니다.\n'
            '부산에서 수작업한 옥상 정원·해안 경계·랜드마크 세부 형태는 자동 복제되지 않습니다.\n'
            '영상 촬영일은 API 제공 정보에 없으며 과거 특정 시점의 모습을 보장하지 않습니다.\n'
            '지도 영상 이용·배포 범위는 사용 중인 VWorld API 이용조건을 확인하세요.\n'
            'Produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.\n'
            '배포 시 출처·라이선스는 MAP3D_README.md를 함께 확인하세요.\n\n'
            + '\n'.join(warnings), encoding='utf8')
        progress('완료', True)
        return out
    except Exception as exc:
        message = str(exc).replace(key, '[REDACTED]')
        report = dict(stage=stage, error_type=type(exc).__name__, message=message,
                      complete=False, output_dir=str(out))
        (out/'error_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
        raise RuntimeError(f'{message}\n진단 파일: {out / "error_report.json"}') from None

def main():
    parser = argparse.ArgumentParser(description='WGS84 좌표로 약 1.1km 정사 3D 모델 생성')
    parser.add_argument('--lat', type=float, help='위도, 예: 35.16046')
    parser.add_argument('--lon', type=float, help='경도, 예: 129.17010')
    parser.add_argument('--size', type=int, default=1100, help='정사 화면의 한 변(m), 기본 1100')
    parser.add_argument('--output', type=Path, help='비어 있는 출력 폴더; 생략하면 자동 생성')
    parser.add_argument('--key-file', type=Path, help='VWorld 키 파일 경로')
    parser.add_argument('--blender', help='Blender 실행 파일 경로')
    parser.add_argument('--render-size', type=int, default=2048)
    parser.add_argument('--greenhouses', choices=('auto','off'), default='auto')
    parser.add_argument('--structure-mode',choices=('original','all_greenhouses'),default='all_greenhouses',help='기본: 모든 건물을 비닐하우스로 가정')
    args = parser.parse_args()
    try:
        lat = args.lat if args.lat is not None else float(input('위도 (예: 35.16046): '))
        lon = args.lon if args.lon is not None else float(input('경도 (예: 129.17010): '))
        result = generate_model(lat, lon, args.size, args.output, args.key_file,
                                args.blender, args.render_size, args.greenhouses,args.structure_mode)
        print(f'저장 완료: {result}', flush=True)
    except (ValueError, RuntimeError, OSError) as exc:
        print(f'오류: {exc}', file=sys.stderr)
        return 1
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
