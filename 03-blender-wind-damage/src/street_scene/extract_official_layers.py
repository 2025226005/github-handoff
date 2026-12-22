"""Clip the downloaded national SHP archives and tree inventory to a local scene."""
import argparse
import csv
from pathlib import Path
from struct import Struct, unpack_from
from zipfile import ZipFile

from prepare_streets import read_json, scale, write_json
from pyproj import CRS, Transformer
from shapely import make_valid
from shapely.geometry import LineString, MultiLineString, Point, Polygon, box, mapping
from shapely.ops import transform


RECORD_HEADER = Struct('>II')
SHAPE_BOX = Struct('<4d')
POINT = Struct('<2d')
BLOCK_SIZE = 4 * 1024 * 1024


def iter_shapes(stream, bounds):
    header = stream.read(100)
    if len(header) != 100 or unpack_from('>I', header)[0] != 9994:
        raise ValueError('Invalid shapefile header')
    xmin, ymin, xmax, ymax = bounds
    pending = b''
    while chunk := stream.read(BLOCK_SIZE):
        data = pending + chunk
        offset = 0
        while offset + 8 <= len(data):
            number, size_words = RECORD_HEADER.unpack_from(data, offset)
            start = offset + 8
            end = start + size_words * 2
            if end > len(data):
                break
            if end >= start + 44:
                left, bottom, right, top = SHAPE_BOX.unpack_from(data, start + 4)
                if left <= xmax and right >= xmin and bottom <= ymax and top >= ymin:
                    yield number, data[start:end]
            offset = end
        pending = data[offset:]
    if pending:
        raise ValueError('Incomplete shapefile record')


def record_geometry(data, polygon):
    kind, = unpack_from('<I', data)
    count, vertices = unpack_from('<2I', data, 36)
    if kind not in ((5, 15, 25) if polygon else (3, 13, 23)):
        raise ValueError(f'Unexpected shapefile geometry type {kind}')
    starts = unpack_from(f'<{count}I', data, 44) + (vertices,)
    start = 44 + 4 * count
    points = list(POINT.iter_unpack(data[start:start + 16 * vertices]))
    parts = [points[a:b] for a, b in zip(starts, starts[1:])]
    if not polygon:
        lines = [part for part in parts if len(part) >= 2]
        return MultiLineString(lines) if len(lines) != 1 else LineString(lines[0])
    result = Polygon()
    for ring in parts:
        if len(ring) >= 4:
            result = result.symmetric_difference(make_valid(Polygon(ring)))
    return result


def geometry_parts(shape, kinds):
    if shape.is_empty:
        return
    if shape.geom_type in kinds:
        yield shape
    elif hasattr(shape, 'geoms'):
        for part in shape.geoms:
            yield from geometry_parts(part, kinds)


def feature(geometry, **properties):
    return dict(type='Feature', geometry=mapping(geometry), properties=properties)


def extract_shapes(archive, bounds, layer, is_polygon, *, clip=True):
    records = []
    kind = {'Polygon', 'MultiPolygon'} if is_polygon else {'LineString', 'MultiLineString'}
    with ZipFile(archive) as source:
        members = [name for name in source.namelist() if name.lower().endswith('.shp')]
        if len(members) != 1:
            raise ValueError(f'Expected one shapefile in {archive.name}')
        path = members[0]
        crs = CRS.from_wkt(source.read(path[:-4] + '.prj').decode('utf-8-sig'))
        native = Transformer.from_crs(4326, crs, always_xy=True).transform_bounds(*bounds.bounds)
        to_wgs84 = Transformer.from_crs(crs, 4326, always_xy=True).transform
        with source.open(path) as stream:
            for number, data in iter_shapes(stream, native):
                transformed = make_valid(transform(to_wgs84, record_geometry(data, is_polygon)))
                if not bounds.intersects(transformed):
                    continue
                geometry = bounds.intersection(transformed) if clip else transformed
                for part in geometry_parts(geometry, kind):
                    records.append(feature(part, layer=layer, archive=archive.name, record=number))
    print(f'{archive.name}: {len(records)} {layer} features', flush=True)
    return records


def extract_trees(path, bounds):
    transforms = {}
    records = []
    with path.open(encoding='cp949', newline='') as source:
        for row in csv.DictReader(source):
            code = row['좌표계코드'].strip()
            if not code.startswith('EPSG:') or not code[5:].isdigit():
                continue
            if code not in transforms:
                native = Transformer.from_crs(4326, code, always_xy=True).transform_bounds(*bounds.bounds)
                transforms[code] = native, Transformer.from_crs(code, 4326, always_xy=True).transform
            native, to_wgs84 = transforms[code]
            try:
                x, y = (float(row[key]) for key in ('지역X좌표', '지역Y좌표'))
            except (ValueError, TypeError):
                continue
            x0, y0, x1, y1 = native
            if not (x0 <= x <= x1 and y0 <= y <= y1):
                continue
            point = Point(to_wgs84(x, y))
            if bounds.covers(point):
                records.append(feature(point, layer='street_tree', species=row['수종명'],
                                       diameter_cm=row['수목흉고직경'], road_name=row['도로구간명'],
                                       municipality=row['시군구명'], tree_number=row['시군구별가로수번호']))
    print(f'{path.name}: {len(records)} street tree features', flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    lon, lat = read_json(Path(__file__).with_name('elcity_road_pilot.json'))['origin_wgs84']
    kx, ky = scale(lat)
    bounds = box(lon - 500 / kx, lat - 500 / ky, lon + 500 / kx, lat + 500 / ky)
    roads = sorted(args.inputs.glob('*도로경계_면_*.zip'))
    coast, = args.inputs.glob('*해안선*.zip')
    trees, = args.inputs.glob('*가로수 현황*.csv')
    if len(roads) != 2:
        raise ValueError('Expected both road boundary ZIP archives')
    features = []
    for path in roads:
        features.extend(extract_shapes(path, bounds, 'road', True))
    if not features:
        raise ValueError('No road boundaries found in this scene')
    features.extend(extract_shapes(coast, bounds, 'coastline', False))
    features.extend(extract_trees(trees, bounds))
    write_json(args.output, dict(type='FeatureCollection', bbox=bounds.bounds, features=features))
    print(f'Clipped data saved: {args.output.resolve()}', flush=True)


if __name__ == '__main__':
    main()
