"""Official VWorld sources and public Copernicus DSM. No credentials in output."""
import io
import json
import math
import os
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
DEFAULT_KEY_FILE = ROOT.parents[1] / 'data/map/VWorld_API.txt'


class VWorldKeyError(ValueError):
    pass


class MapSourceError(RuntimeError):
    pass


def read_key(key_file=None):
    key = os.environ.get('VWORLD_API_KEY', '').strip()
    if key:
        return key
    path = Path(key_file) if key_file else DEFAULT_KEY_FILE
    try:
        content = path.read_text(encoding='utf-8-sig').strip()
    except FileNotFoundError:
        content = ''
    except (OSError,UnicodeError):
        raise VWorldKeyError(f'VWorld 키 파일을 읽을 수 없습니다. {path} 또는 VWORLD_API_KEY를 확인하세요.') from None
    if not content:
        raise VWorldKeyError(f'VWorld 키가 없거나 비어 있습니다. {path} 또는 VWORLD_API_KEY를 설정하세요.')
    match = re.search(r'^\s*Vworld\s*:\s*(\S+)\s*$', content, re.I | re.M)
    if match:
        return match[1]
    if len(content.split()) == 1 and ':' not in content:
        return content
    raise VWorldKeyError(f'VWorld 키 파일 형식을 확인하세요. {path}에 키 한 개를 저장하세요.')


def show_vworld_key_status(offline):
    if not offline:
        try:
            read_key()
        except VWorldKeyError as error:
            print(f'[API 경고] VWorld 건물·항공영상 · {error} 저장된 자료가 없는 지역은 생성에 실패합니다.',
                  file=sys.stderr,flush=True)


def acquisition_error(label, error, *, vworld=True):
    text = str(error)
    safe = (r'자료 요청 실패: HTTP \d{3}|자료 요청 실패: 연결 또는 응답 시간 초과|'
            r'VWorld 건물 API 오류: [A-Za-z0-9_-]{1,64}|항공 타일이 없거나 유효하지 않습니다: \d+/\d+/\d+|'
            r'지형 자료가 GeoTIFF 형식이 아닙니다\.')
    detail = text if re.fullmatch(safe,text) else type(error).__name__
    action = 'API 키, 접속 권한, 호출 한도와 인터넷 연결을 확인하세요.' if vworld else '인터넷 연결과 지형 자료 서버를 확인하세요.'
    return MapSourceError(f'{label} 자료를 불러오지 못했습니다 ({detail}). {action}')

def request_bytes(url, params=None, attempts=3):
    if params:
        url += '?' + urlencode(params)
    for attempt in range(attempts):
        try:
            request = Request(url, headers={'User-Agent': 'CoordinateMap3D/1.0',
                                           'Referer': 'http://localhost/'})
            with urlopen(request, timeout=45) as response:
                return response.read(), response.headers.get('Content-Type', '')
        except HTTPError as exc:
            code = exc.code
            exc.close()
            if code not in (429, 500, 502, 503, 504) or attempt == attempts - 1:
                # Never expose the exception URL: it contains a secret key.
                raise RuntimeError(f'자료 요청 실패: HTTP {code}') from None
        except (URLError, TimeoutError, OSError):
            if attempt == attempts - 1:
                raise RuntimeError('자료 요청 실패: 연결 또는 응답 시간 초과') from None
        time.sleep(1 + attempt)

def parse_building_response(body, key):
    try:
        response = json.loads(body.decode('utf8').replace(key, '[REDACTED]'))['response']
        status = response['status']
        if status == 'NOT_FOUND':
            return [], 0
        if status != 'OK':
            code = response.get('error', {}).get('code', 'UNKNOWN')
            # API error codes only, not arbitrary server text/URLs.
            code = re.sub(r'[^A-Za-z0-9_-]', '', str(code))[:64]
            raise RuntimeError(f'VWorld 건물 API 오류: {code}')
        features = response['result']['featureCollection']['features']
        total = int(response['record']['total'])
        if total < 0 or not isinstance(features, list):
            raise ValueError()
        return features, total
    except (KeyError, ValueError, TypeError):
        raise RuntimeError('VWorld 건물 응답 형식이 올바르지 않습니다.') from None

def building_features(bbox, key):
    features, seen = [], set()
    for page in range(1, 1001):
        params = dict(service='data', version='2.0', request='GetFeature',
                      data='LT_C_SPBD', key=key, format='json', size=1000, page=page,
                      geomFilter='BOX(' + ','.join(map(str, bbox)) + ')',
                      crs='EPSG:4326', domain='localhost', geometry='true', attribute='true')
        body, _ = request_bytes('https://api.vworld.kr/req/data', params)
        current, total = parse_building_response(body, key)
        if total == 0 and not features:
            return []
        before = len(features)
        for feature in current:
            ident = feature.get('id') or json.dumps(feature, sort_keys=True)
            if ident not in seen:
                seen.add(ident)
                features.append(feature)
        if len(features) == before:
            raise RuntimeError('건물 API 페이지가 반복되거나 중단되었습니다. 부분 모델을 생성하지 않습니다.')
        if len(features) >= total:
            return features
    raise RuntimeError('건물 API 페이지 제한을 초과했습니다.')

def dem_names(bbox):
    west, south, east, north = bbox
    names = []
    for lat in range(math.floor(south), math.ceil(north)):
        for lon in range(math.floor(west), math.ceil(east)):
            ns, ew = ('N' if lat >= 0 else 'S'), ('E' if lon >= 0 else 'W')
            names.append(f'Copernicus_DSM_COG_10_{ns}{abs(lat):02d}_00_{ew}{abs(lon):03d}_00_DEM')
    return names

def acquire(config, key):
    import numpy as np
    from PIL import Image
    out = Path(config['output_dir'])
    cache = ROOT / '.cache/map3d'
    (cache / 'tiles').mkdir(parents=True, exist_ok=True)
    (cache / 'dem').mkdir(exist_ok=True)
    lon, lat = config['longitude'], config['latitude']
    kx, ky = config['metres_per_degree']
    xmin, ymin, xmax, ymax = config['extent_local_m']
    bbox = [lon + xmin/kx, lat + ymin/ky, lon + xmax/kx, lat + ymax/ky]
    try:
        features = building_features(bbox, key)
    except RuntimeError as error:
        raise acquisition_error('VWorld 건물 윤곽',error) from None
    (out / 'buildings.geojson').write_text(json.dumps(dict(type='FeatureCollection', features=features), ensure_ascii=False), encoding='utf8')
    print(f'건물 자료: {len(features)}개 레코드', flush=True)
    zoom, tile_count = 18, 2**18
    def pixel(lon1, lat1):
        return ((lon1+180)/360*tile_count*256,
                (1-math.asinh(math.tan(math.radians(lat1)))/math.pi)/2*tile_count*256)
    nw, se = pixel(bbox[0], bbox[3]), pixel(bbox[2], bbox[1])
    # Extra right/bottom sample protects bilinear interpolation at tile boundaries.
    x0, y0 = (math.floor((v-1)/256) for v in nw)
    x1, y1 = (math.floor((v+1)/256) for v in se)
    jobs = [(x, y) for y in range(y0, y1+1) for x in range(x0, x1+1)]
    def tile(x, y):
        target = cache / 'tiles' / f'{zoom}_{x}_{y}.jpg'
        if not target.exists():
            candidates = [ROOT / 'output/site_20260903/tiles' / target.name]
            candidates += [ROOT / 'output' / directory / 'tiles' / f'satellite_{zoom}_{x}_{y}.jpeg'
                           for directory in ('vworld_audit', 'vworld_fixed')]
            old = next((p for p in candidates if p.is_file()), None)
            if old:
                data = old.read_bytes()
            else:
                data, _ = request_bytes(f'https://api.vworld.kr/req/wmts/1.0.0/{key}/Satellite/{zoom}/{y}/{x}.jpeg')
            try:
                with Image.open(io.BytesIO(data)) as image:
                    if image.size != (256, 256):
                        raise ValueError()
                    image.load()
            except Exception:
                raise RuntimeError(f'항공 타일이 없거나 유효하지 않습니다: {zoom}/{x}/{y}') from None
            target.write_bytes(data)
        with Image.open(target) as image:
            return x, y, image.convert('RGB')
    mosaic = Image.new('RGB', ((x1-x0+1)*256, (y1-y0+1)*256))
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, future in enumerate(as_completed([pool.submit(tile, *job) for job in jobs]), 1):
            try:
                x, y, image = future.result()
            except RuntimeError as error:
                raise acquisition_error('VWorld 항공영상',error) from None
            mosaic.paste(image, ((x-x0)*256, (y-y0)*256))
            if i % 40 == 0:
                print(f'항공 타일: {i}/{len(jobs)}', flush=True)
    texel = .5
    width, height = round((xmax-xmin)/texel), round((ymax-ymin)/texel)
    xs, ys = xmin+(np.arange(width)+.5)*texel, ymax-(np.arange(height)+.5)*texel
    px = (lon+xs/kx+180)/360*tile_count*256-x0*256-.5
    py = (1-np.arcsinh(np.tan(np.radians(lat+ys/ky)))/np.pi)/2*tile_count*256-y0*256-.5
    ix, iy = np.floor(px).astype(int), np.floor(py).astype(int)
    tx, ty = px-ix, py-iy
    src, output = np.array(mosaic), np.zeros((height, width, 3), np.uint8)
    for channel in range(3):
        top = src[iy[:,None],ix[None,:],channel]*(1-tx)+src[iy[:,None],ix[None,:]+1,channel]*tx
        bottom = src[iy[:,None]+1,ix[None,:],channel]*(1-tx)+src[iy[:,None]+1,ix[None,:]+1,channel]*tx
        output[:,:,channel] = np.clip(top*(1-ty[:,None])+bottom*ty[:,None],0,255).astype(np.uint8)
    Image.fromarray(output).save(out / 'vworld_reference.png')
    pad = 200
    dem_bbox = [lon+(xmin-pad)/kx, lat+(ymin-pad)/ky, lon+(xmax+pad)/kx, lat+(ymax+pad)/ky]
    dem_files = []
    for name in dem_names(dem_bbox):
        target = cache / 'dem' / (name + '.tif')
        if not target.exists():
            old = ROOT / 'output/site_20260903/copernicus_glo30_N36E127.tif'
            if name == 'Copernicus_DSM_COG_10_N36_00_E127_00_DEM' and old.is_file():
                shutil.copyfile(old, target)
            else:
                print(f'지형 다운로드: {name}', flush=True)
                url = f'https://copernicus-dem-30m.s3.eu-central-1.amazonaws.com/{name}/{name}.tif'
                try:
                    data, _ = request_bytes(url)
                except RuntimeError as error:
                    raise acquisition_error('Copernicus DSM',error,vworld=False) from None
                if data[:4] not in (b'II*\x00', b'MM\x00*', b'II+\x00', b'MM\x00+'):
                    raise acquisition_error('Copernicus DSM',RuntimeError('지형 자료가 GeoTIFF 형식이 아닙니다.'),vworld=False)
                temporary = target.with_suffix('.part')
                temporary.write_bytes(data)
                temporary.replace(target)
        dem_files.append(str(target))
    manifest = dict(accessed_utc=datetime.now(timezone.utc).isoformat(), origin_wgs84=[lon,lat],
                    extent_local_m=config['extent_local_m'],
                    satellite=dict(provider='VWorld', zoom=zoom, tiles=len(jobs), image_texel_m=texel,
                                   capture_date='Not supplied by the API; not inferred from access date.'),
                    buildings=dict(provider='VWorld', layer='LT_C_SPBD', records=len(features), measured_height_available=False),
                    terrain=dict(provider='Copernicus GLO-30 Public', files=dem_files, crop_bbox_wgs84=dem_bbox,
                                 nominal_spacing_m=30, type='DSM; approximate graphical ground, not surveyed DTM',
                                 source='https://registry.opendata.aws/copernicus-dem/'))
    (out / 'source_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf8')

def prepare_terrain(config):
    import numpy as np
    import rasterio
    from rasterio.merge import merge
    out = Path(config['output_dir'])
    manifest = json.loads((out / 'source_manifest.json').read_text(encoding='utf8'))
    sources = [rasterio.open(path) for path in manifest['terrain']['files']]
    try:
        if any(src.crs.to_epsg() != 4326 for src in sources):
            raise RuntimeError('예상하지 못한 지형 좌표계입니다.')
        values, transform = merge(sources, bounds=manifest['terrain']['crop_bbox_wgs84'],
                                  nodata=-32767, dtype='float32', indexes=[1])
    finally:
        for source in sources:
            source.close()
    z = values[0]
    if not np.isfinite(z).all() or np.any(z == -32767):
        raise RuntimeError('선택 범위에 지형 자료가 없습니다. 평탄한 가상 지형으로 대체하지 않습니다.')
    xs = (transform.c+(np.arange(z.shape[1])+.5)*transform.a-config['longitude'])*config['metres_per_degree'][0]
    ys = (transform.f+(np.arange(z.shape[0])+.5)*transform.e-config['latitude'])*config['metres_per_degree'][1]
    np.savez_compressed(out / 'public_dsm_crop.npz', x=xs, y=ys, z=z)
    report = dict(source_crs='EPSG:4326', crop_shape=list(z.shape),
                  grid_spacing_local_m=[float(abs(xs[1]-xs[0])),float(abs(ys[1]-ys[0]))],
                  raw_elevation_range_m=[float(z.min()),float(z.max())])
    (out / 'terrain_raster_manifest.json').write_text(json.dumps(report, indent=2), encoding='utf8')
