"""Fetch public street facility coordinates."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlencode
from urllib.request import build_opener, HTTPRedirectHandler

from extract_official_layers import feature, read_json, write_json
from pyproj import Transformer
from shapely.geometry import Point, box


TRAFFIC_SIGNAL_KEY = '전국신호등표준데이터_api.txt'
TRAFFIC_SIGNAL_ENDPOINT = 'https://api.data.go.kr/openapi/tn_pubr_public_traffic_light_api'
FACILITY_API_KEYS = {
    'streetlight': '행정안전부_공통POI_가로등_api.txt',
    'crosswalk': '전국횡단보도표준데이터_api.txt',
    'parking': '전국주차장정보표준데이터_api.txt',
    'traffic_signal': TRAFFIC_SIGNAL_KEY,
}
VEHICLE_SIGNAL_TYPES = {'1', '01', '차량등', '차량신호등', '5', '05', '차량보조등'}


def read_facility_key(folder, layer):
    token = unquote((folder/FACILITY_API_KEYS[layer]).read_text(encoding='utf-8-sig').strip())
    if not token.strip():
        raise FileNotFoundError('공공시설 API 키가 비어 있습니다.')
    if any(char.isspace() for char in token):
        raise ValueError('공공시설 API 키는 공백 없이 한 줄이어야 합니다.')
    return token


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def fetch_page(endpoint, key, page, params):
    query = urlencode(dict(params, serviceKey=key, pageNo=page, numOfRows=1000))
    for attempt in range(3):
        try:
            with build_opener(NoRedirect).open(endpoint + '?' + query, timeout=25) as response:
                payload = json.load(response)
            break
        except HTTPError as exc:
            status = exc.code
            exc.close()
            if (status < 500 and status != 429) or attempt == 2:
                raise RuntimeError(f'Official endpoint returned HTTP {status}') from None
        except (OSError, URLError, ValueError) as exc:
            if attempt == 2:
                raise RuntimeError(f'Official endpoint response failed ({type(exc).__name__})') from None
        time.sleep(.8 * (attempt + 1))
    core = payload.get('response', payload)
    code = str(core.get('header', {}).get('resultCode', ''))
    if code == '03':
        return 0, []
    if code not in {'0', '00'}:
        safe_code = code if re.fullmatch(r'[0-9]{1,3}', code) else 'unavailable'
        raise RuntimeError(f'Official endpoint service code: {safe_code}')
    body = core.get('body')
    if isinstance(body, list):
        return int(core['totalCount']), body
    items = body.get('items') or []
    if isinstance(items, dict):
        items = items.get('item', [])
    if isinstance(items, dict):
        items = [items]
    return int(body['totalCount']), items


def collect(endpoint, key, params, converter, *, max_pages=150):
    total, first = fetch_page(endpoint, key, 1, params)
    if not first:
        if total:
            raise RuntimeError('Incomplete response; the first page is empty although totalCount is nonzero')
        return total, []
    pages = math.ceil(total / len(first))
    if max_pages is not None and pages > max_pages:
        raise RuntimeError('The query returned too many pages for the pilot')
    rows = [item for row in first if (item := converter(row)) is not None]

    def next_page(page):
        return fetch_page(endpoint, key, page, params)

    seen = len(first)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for page_total, page_rows in pool.map(next_page, range(2, pages + 1)):
            if page_total != total or not page_rows:
                raise RuntimeError('The result changed during pagination')
            seen += len(page_rows)
            rows.extend(item for row in page_rows if (item := converter(row)) is not None)
    if seen != total:
        raise RuntimeError('Incomplete response; the collected page lengths do not match totalCount')
    return total, rows


def collect_points(folder, bounds, layer, *, emd_code='26350106'):
    specifications = {
        'streetlight': ('https://www.safetydata.go.kr/V2/api/DSSP-IF-00084',
                        dict(returnType='json', emdCd=emd_code)),
        'crosswalk': ('https://api.data.go.kr/openapi/tn_pubr_public_crosswalk_api',
                      dict(type='json')),
        'parking': ('https://api.data.go.kr/openapi/tn_pubr_prkplce_info_api',
                    dict(type='json')),
        'traffic_signal': (TRAFFIC_SIGNAL_ENDPOINT, dict(type='json')),
    }
    endpoint, params = specifications[layer]
    key = read_facility_key(folder,layer)
    web_mercator_to_wgs84 = Transformer.from_crs(3857, 4326, always_xy=True)

    def convert(row):
        try:
            if layer == 'streetlight':
                lon, lat = web_mercator_to_wgs84.transform(float(row['XMAP_CRTS']), float(row['YMAP_CRTS']))
            else:
                lon, lat = float(row['longitude']), float(row['latitude'])
        except (KeyError, TypeError, ValueError):
            return None
        point = Point(lon, lat)
        if not math.isfinite(lon) or not math.isfinite(lat) or not bounds.covers(point):
            return None
        if layer == 'streetlight':
            return feature(point, layer=layer, id=row.get('SN'), type_name=row.get('FCLT_TYPE'))
        if layer == 'parking':
            return feature(point, layer=layer, id=row.get('prkplceNo'), name=row.get('prkplceNm'),
                           type_name=row.get('prkplceType'), spaces=row.get('prkcmprt'))
        if layer == 'traffic_signal':
            signal_type = str(row.get('tfclghtSe', '')).strip().replace(' ', '')
            if signal_type not in VEHICLE_SIGNAL_TYPES:
                return None
            return feature(point, layer=layer, id=row.get('tfclghtManageNo'), type_name=signal_type,
                           municipality=row.get('signguNm'), province=row.get('ctprvnNm'),
                           road_name=row.get('roadRouteNm'), installation=row.get('sgngnrInstlMthd'))
        return feature(point, layer=layer, id=row.get('crslkManageNo'), road_name=row.get('roadNm'),
                       width_m=row.get('bt'), length_m=row.get('et'), lanes=row.get('cartrkCo'),
                       pedestrian_signal=row.get('tfclghtYn'))

    total, rows = collect(endpoint, key, params, convert, max_pages=None if layer=='traffic_signal' else 150)
    return dict(endpoint=endpoint, source_records=total, clipped_records=len(rows)), rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    vectors = Path(__file__).with_name('data') / 'elcity_1km.geojson'
    bounds = box(*read_json(vectors)['bbox'])
    layers = ('streetlight', 'crosswalk', 'parking')
    features, info = [], {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {layer: pool.submit(collect_points, args.inputs, bounds, layer) for layer in layers}
        for layer, job in jobs.items():
            try:
                info[layer], rows = job.result()
            except (RuntimeError, OSError, TypeError, ValueError, KeyError) as exc:
                message = str(exc) if isinstance(exc, RuntimeError) else type(exc).__name__
                info[layer] = dict(error=message)
                print(f'{layer}: {message}', flush=True)
                continue
            features.extend(rows)
            print(f'{layer}: {len(rows)} in the scene / {info[layer]["source_records"]} source records', flush=True)
    write_json(args.output, dict(type='FeatureCollection', bbox=bounds.bounds, features=features, sources=info))


if __name__ == '__main__':
    main()
