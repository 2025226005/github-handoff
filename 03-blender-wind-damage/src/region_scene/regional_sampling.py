"""Resolve a Korean administrative region and plan a north-up capture grid."""

import json
import math
import random
import re
from urllib.parse import urlencode
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from runtime import CACHE, read_json, scale, write_json
from shapely import make_valid, union_all
from shapely.geometry import box, mapping, shape
from shapely.prepared import prep

from dataset_registry import bounds
from map3d_sources import read_key,MapSourceError,acquisition_error


ENDPOINT = 'https://api.vworld.kr/req/data'
PROVINCE = ('LT_C_ADSIDO_INFO', 'ctprvn_cd', 'ctp_kor_nm')
DISTRICT = ('LT_C_ADSIGG_INFO', 'sig_cd', 'sig_kor_nm')
CATALOG_EXTENT = 'BOX(124,32,132,39)'
REGION_FLIGHT_HEIGHT_M = 150
REGION_TERRAIN_SIZE_M = 240
GRID_GAP_M = 2
PROVINCE_ALIASES = {'충북': '충청북도', '충남': '충청남도', '전북': '전북특별자치도',
                    '경북': '경상북도', '경남': '경상남도'}


def _features(layer, offline, *, code_field=None, code=None):
    if offline:
        raise RuntimeError('지역 경계가 캐시에 없습니다. 인터넷 연결 상태에서 처음 한 번 실행하세요.')
    token = read_key()
    params = dict(service='data', version='2.0', request='GetFeature', data=layer, format='json',
                  size=100, crs='EPSG:4326', domain='localhost', key=token,
                  geometry=str(code is not None).lower(), attribute='true')
    if code is None:
        params['geomFilter'] = CATALOG_EXTENT
    else:
        params['attrFilter'] = f'{code_field}:=:{code}'
    records = []
    total = pages = None
    for page in range(1, 21):
        request = Request(ENDPOINT + '?' + urlencode(dict(params, page=page)),
                          headers={'Referer': 'http://localhost/', 'User-Agent': 'RegionalWindDataset/1.0'})
        try:
            with urlopen(request, timeout=30) as response:
                data = response.read(32 * 1024 * 1024 + 1)
            if len(data) > 32 * 1024 * 1024:
                raise ValueError('Oversize response')
            payload = json.loads(data)['response']
        except HTTPError as exc:
            status=exc.code
            exc.close()
            raise acquisition_error('VWorld 행정구역 경계',RuntimeError(f'자료 요청 실패: HTTP {status}')) from None
        except (OSError, ValueError, KeyError) as exc:
            raise acquisition_error('VWorld 행정구역 경계',exc) from None
        if payload.get('status') != 'OK':
            raise MapSourceError(f'VWorld 행정구역 경계({layer})를 불러오지 못했습니다. API 키, 이용 권한과 호출 한도를 확인하세요.')
        reported = int(payload['record']['total'])
        page_count = int(payload['page']['total'])
        if page == 1:
            total, pages = reported, page_count
        if reported != total or page_count != pages:
            raise RuntimeError('브이월드 행정구역 응답의 건수가 페이지마다 다릅니다.')
        records.extend(payload['result']['featureCollection']['features'])
        if page == pages:
            if len(records) != total:
                raise RuntimeError('브이월드 행정구역 자료를 모두 받지 못했습니다.')
            return records
    raise RuntimeError('브이월드 행정구역 자료가 조회 페이지 한도를 넘었습니다.')


def _normalize(text):
    suffix = r'(통합특별시|특별자치도|특별자치시|특별시|광역시|도|시|군|구)$'
    return ''.join(re.sub(suffix, '', word) if len(word) > 2 else word for word in text.split())


def _choose_region(name, provinces, districts):
    requested = PROVINCE_ALIASES.get(name.strip(), name.strip())
    key = _normalize(requested)
    for row in provinces:
        title, code = row['ctp_kor_nm'], row['ctprvn_cd']
        short = _normalize(title)
        if requested in {code, title, short, short + title[-1]}:
            return title, PROVINCE, [code]

    matches = {}
    for row in districts:
        code, title, full = row['sig_cd'], row['sig_kor_nm'], row['full_nm']
        if requested == code or key in {_normalize(title), _normalize(full)}:
            matches.setdefault(full, []).append(code)
        parts = title.split()
        if len(parts) > 1 and parts[0].endswith('시'):
            parent = full.rsplit(' ', 1)[0]
            if key in {_normalize(parts[0]), _normalize(parent)}:
                matches.setdefault(parent, []).append(code)
    if len(matches) > 1:
        raise ValueError('지역명이 여러 곳에 해당합니다. 전체 행정구역명을 입력하세요. ' + ', '.join(sorted(matches)))
    if not matches:
        raise ValueError(f'행정구역을 찾지 못했습니다. 시도 또는 시군구의 공식 명칭을 입력하세요. ({name})')
    title, codes = next(iter(matches.items()))
    return title, DISTRICT, sorted(set(codes))


def region_boundary(name, *, offline=False):
    folder = CACHE / 'sampling/administrative'
    catalog = folder / 'catalog.json'
    if catalog.is_file():
        listings = read_json(catalog)
    else:
        listings = [[feature['properties'] for feature in _features(item[0], offline)]
                    for item in (PROVINCE, DISTRICT)]
        write_json(catalog, listings)
    title, (layer, code_field, _), codes = _choose_region(name, *listings)
    path = folder / ('_'.join(codes) + '.geojson')
    if path.is_file():
        return read_json(path)

    parts = []
    for code in codes:
        features = _features(layer, offline, code_field=code_field, code=code)
        matched = [shape(f['geometry']) for f in features if f['properties'][code_field] == code]
        if not matched:
            raise RuntimeError(f'행정구역 코드 {code}의 경계 도형이 없습니다.')
        parts.extend(make_valid(geometry) for geometry in matched)
    region = union_all(parts)
    if region.is_empty or region.area <= 0:
        raise RuntimeError('행정구역 경계가 비어 있습니다.')
    boundary = dict(type='Feature', geometry=mapping(region),
                    properties=dict(name=title, codes=codes, layer=layer, source=ENDPOINT))
    write_json(path, boundary)
    return boundary


def capture_grid(boundary, footprint_m, seed):
    """Use metric spacing in WGS84 rows to match the renderer's north-up coordinates."""
    region = prep(boundary)
    west, south, east, north = boundary.bounds
    spacing = footprint_m + GRID_GAP_M
    vertical_scale = max(scale(south)[1], scale(north)[1])
    lat_step = spacing / vertical_scale
    centers = []
    for row in range(math.ceil(south / lat_step), math.floor(north / lat_step) + 1):
        lat = row * lat_step
        lon_step = spacing / scale(lat)[0]
        for col in range(math.ceil(west / lon_step), math.floor(east / lon_step) + 1):
            lon = col * lon_step
            if region.covers(box(*bounds(lon, lat, footprint_m))):
                centers.append([lon, lat])
    random.Random(seed).shuffle(centers)
    return centers
