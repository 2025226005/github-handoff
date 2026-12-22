"""Load and locally clip the user's public road and street datasets."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import sys
import time

from shapely.geometry import box, shape

from extract_official_layers import extract_shapes, extract_trees
from fetch_official_points import FACILITY_API_KEYS, TRAFFIC_SIGNAL_ENDPOINT, collect_points, read_facility_key
from runtime import MAP_INPUTS, key, read_json, scale, write_json


DEFAULT_INPUTS = MAP_INPUTS
API_CACHE_AGE = 7 * 86400
KOREA = box(124, 33, 132, 39)
PARKING_ARCHIVE_PATTERN = 'N3A_C0430000.zip'
TRAFFIC_SIGNAL_CACHE = 'api_traffic_signal_v2.json'
FACILITY_LABELS = dict(streetlight='가로등',crosswalk='횡단보도',parking='주차장',traffic_signal='차량 신호등')


def facility_key_issue(inputs, layer):
    try:
        read_facility_key(inputs,layer)
    except FileNotFoundError:
        return 'missing_key'
    except (OSError, ValueError):
        return 'unreadable_key'
    return None


def show_facility_status(inputs, layer, info, seen):
    status, issue = info['status'], info.get('api_issue')
    kind = '경고'
    if issue in ('missing_key', 'unreadable_key'):
        reason = '키 파일이 없거나 비어 있습니다' if issue == 'missing_key' else '키 파일을 읽을 수 없거나 형식이 올바르지 않습니다'
        detail = f'{reason}. {inputs/FACILITY_API_KEYS[layer]} 설정을 확인하세요.'
    elif issue == 'request_failed':
        error = f' ({info["error"]})' if info.get('error') else ''
        detail = f'API 조회 실패{error}. 키, 이용 권한, 호출 한도와 인터넷 연결을 확인하세요.'
    elif status == 'offline_miss':
        detail = '오프라인 실행에 사용할 캐시가 없습니다.'
    elif status == 'no_boundary_file':
        detail = f'주차장 경계 파일({PARKING_ARCHIVE_PATTERN})이 없어 경계 기반 주차 차량을 배치할 수 없습니다.'
    elif status == 'no_area_code':
        detail = '조회에 필요한 법정동 코드를 확인할 수 없습니다.'
    elif status == 'no_local_boundary':
        return
    elif info.get('clipped_records') == 0:
        mode = 'API 조회 성공' if status == 'api' else '저장 자료 확인'
        detail = f'{mode} · 촬영 범위 내 0건'
        kind = '안내'
    else:
        return
    marker = (layer,issue,status,info.get('error'))
    if marker in seen:
        return
    seen.add(marker)
    if kind == '경고':
        if status in ('cached','offline_cache','stale_cache','elcity_reference'):
            detail += f' 저장된 자료 사용 · 촬영 범위 내 {info["clipped_records"]}건.'
        elif status not in ('no_boundary_file','no_area_code'):
            detail += ' 공식 좌표를 불러오지 못했습니다.'
    print(f'[API {kind}] {FACILITY_LABELS[layer]} · {detail}',file=sys.stderr,flush=True)


def clip_records(rows, bounds):
    return [row for row in rows if bounds.covers(shape(row['geometry']))]


def clip_vector(inputs, cache, bounds, layer):
    pattern = {'coastline': '*해안선*.zip', 'street_tree': '*가로수 현황*.csv',
               'parking_area': PARKING_ARCHIVE_PATTERN}[layer]
    paths = sorted(inputs.glob(pattern))
    if not paths:
        return dict(status='missing_file', clipped_records=0), []
    snapshots = [(file.name, file.stat().st_size, file.stat().st_mtime_ns) for file in paths]
    target = cache / f'{layer}_{key([snapshots, bounds.bounds])}.json'
    if target.is_file():
        rows = read_json(target)
    else:
        rows = []
        for path in paths:
            if layer == 'street_tree':
                rows.extend(extract_trees(path, bounds))
            else:
                is_parking = layer == 'parking_area'
                rows.extend(extract_shapes(path, bounds, layer, is_parking, clip=not is_parking))
        write_json(target, rows)
    return dict(status='local_file', files=[path.name for path in paths], clipped_records=len(rows)), rows


def api_records(inputs, cache, bounds, layer, offline, emd_code=None):
    name = f'{layer}_{emd_code}' if emd_code else layer
    path = cache / (TRAFFIC_SIGNAL_CACHE if layer == 'traffic_signal' else f'api_{name}_v2.json')
    previous = read_json(path) if path.is_file() else None
    status = 'offline_cache' if offline else 'cached'
    error = None
    issue = None if offline else facility_key_issue(inputs,layer)
    if not offline and not issue and (previous is None or time.time() - previous['fetched_at'] >= API_CACHE_AGE):
        try:
            info, rows = collect_points(inputs, KOREA, layer, **({'emd_code': emd_code} if emd_code else {}))
            previous = dict(info=info, rows=rows, fetched_at=time.time())
            write_json(path, previous)
            status = 'api'
        except (RuntimeError, OSError, TypeError, ValueError, KeyError) as exc:
            message = str(exc)
            error = message if re.fullmatch(r'Official endpoint returned HTTP \d{3}|Official endpoint service code: \d{1,3}',message) else type(exc).__name__
            issue = 'request_failed'
            status = 'stale_cache'
    if previous is not None:
        rows = clip_records(previous['rows'], bounds)
        return {**previous['info'], 'status': status, 'clipped_records': len(rows), 'error': error, 'api_issue': issue}, rows

    unavailable = dict(status='offline_miss' if offline else 'api_unavailable', clipped_records=0,error=error,api_issue=issue)
    if layer == 'traffic_signal':
        return dict(unavailable,endpoint=TRAFFIC_SIGNAL_ENDPOINT), []

    pilot_path = Path(__file__).with_name('data') / 'elcity_points.geojson'
    if pilot_path.is_file() and (layer != 'streetlight' or emd_code == '26350106'):
        pilot = read_json(pilot_path)
        if bounds.intersects(box(*pilot['bbox'])):
            rows = clip_records((r for r in pilot['features'] if r['properties']['layer'] == layer), bounds)
            return dict(unavailable,status='elcity_reference',clipped_records=len(rows)), rows
    return unavailable, []


def scene_bounds(prepared):
    lon, lat = prepared['origin_wgs84']
    kx, ky = scale(lat)
    half = prepared['extent_m'] / 2
    return box(lon - half / kx, lat - half / ky, lon + half / kx, lat + half / ky)


def collect_parking_features(prepared, inputs, cache, offline):
    bounds = scene_bounds(prepared)
    info, areas = clip_vector(inputs, cache, bounds, 'parking_area')
    if not areas:
        return dict(status='no_boundary_file' if info['status']=='missing_file' else 'no_local_boundary',clipped_records=0), []
    info, points = api_records(inputs, cache, bounds, 'parking', offline)
    return info, [*areas, *points]


def collect_signal_features(prepared, inputs, cache, offline):
    return api_records(inputs, cache, scene_bounds(prepared), 'traffic_signal', offline)


def collect_coordinate_sources(prepared, inputs, cache, offline):
    bounds = scene_bounds(prepared)
    # VWorld's building-management identifiers start with the legal dong code.
    identifiers = [str(row['building_id']) for row in prepared['buildings']]
    codes = sorted({value[:8] for value in identifiers if len(value) >= 19 and value.isdecimal()})
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {layer: pool.submit(clip_vector, inputs, cache, bounds, layer)
                for layer in ('coastline', 'street_tree', 'parking_area')}
        jobs.update({layer: pool.submit(api_records, inputs, cache, bounds, layer, offline)
                     for layer in ('crosswalk', 'parking', 'traffic_signal')})
        lamps = {code: pool.submit(api_records, inputs, cache, bounds, 'streetlight', offline, code) for code in codes}
        results = {name: job.result() for name, job in jobs.items()}
        lamp_results = {code: job.result() for code, job in lamps.items()}
    features = [record for _, rows in results.values() for record in rows]
    features.extend(record for _, rows in lamp_results.values() for record in rows)
    sources = {name: info for name, (info, _) in results.items()}
    sources['streetlight'] = {code: info for code, (info, _) in lamp_results.items()}
    return dict(type='FeatureCollection', bbox=bounds.bounds, features=features, sources=sources)
