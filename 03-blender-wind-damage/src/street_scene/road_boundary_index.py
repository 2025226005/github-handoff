"""Index the locally downloaded NGII road polygons for repeated regional queries."""

from pathlib import Path
import shutil
from zipfile import ZipFile

import numpy as np
from pyproj import CRS, Transformer
from shapely import make_valid, transform as transform_geometry, union_all
from shapely.geometry import box
from shapely.ops import transform

from extract_official_layers import record_geometry
from runtime import MAP_INPUTS, key, projection, scale


def road_archives(directory=None):
    directory = Path(directory) if directory is not None else MAP_INPUTS
    paths = sorted(directory.glob('*도로경계_면_*.zip'))
    if len(paths) != 2:
        raise RuntimeError(f'전국 도로경계면 ZIP 두 파일을 찾을 수 없습니다. {directory}')
    return paths


def road_snapshot(paths):
    return [dict(name=p.name, bytes=p.stat().st_size, modified_ns=p.stat().st_mtime_ns) for p in paths]


class RoadBoundaryIndex:
    def __init__(self, paths, cache):
        self.snapshot = road_snapshot(paths)
        self.sources = []
        for path, stamp in zip(paths, self.snapshot):
            with ZipFile(path) as archive:
                names = {name.lower(): name for name in archive.namelist()}
                members = [name for name in names if name.endswith('.shp')]
                if not members:
                    raise ValueError(f'SHP 도형이 없는 도로경계 ZIP입니다. {path.name}')
                for member in members:
                    signature = dict(source=stamp, version=1)
                    if len(members) > 1:
                        signature['member'] = member
                    self._index_archive_member(archive, names, member[:-4], cache / key(signature), path.name)

    def _index_archive_member(self, archive, names, member, folder, zip_name):
        folder.mkdir(parents=True, exist_ok=True)
        crs = CRS.from_wkt(archive.read(names[member + '.prj']).decode('utf-8-sig'))
        for suffix in ('.shp', '.shx'):
            info = archive.getinfo(names[member + suffix])
            target = folder / ('roads' + suffix)
            if not target.is_file() or target.stat().st_size != info.file_size:
                print(f'도로경계 인덱스 준비 중: {zip_name} {suffix}', flush=True)
                temporary = target.with_suffix(suffix + '.part')
                with archive.open(info) as source, temporary.open('wb') as dst:
                    shutil.copyfileobj(source, dst, 4 * 1024 * 1024)
                temporary.replace(target)
        index = np.memmap(folder / 'roads.shx', mode='r', dtype='>u4', offset=100).reshape(-1, 2)
        if not len(index):
            return
        data = np.memmap(folder / 'roads.shp', mode='r', dtype=np.uint8)
        indexed = folder / 'bounds.npy'
        if not indexed.is_file():
            print(f'도로경계 인덱스 생성 중: {len(index):,}개 도형', flush=True)
            temporary = indexed.with_suffix('.part')
            bounds = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.int32, shape=(4, len(index)))
            for start in range(0, len(index), 50_000):
                stop = min(start + 50_000, len(index))
                offsets = index[start:stop, 0].astype(np.int64) * 2
                valid = index[start:stop, 1] >= 22
                coordinates = data[offsets[valid, None] + np.arange(12, 44)].view('<f8').reshape(-1, 4)
                block = bounds[:, start:stop]
                block[:2] = np.iinfo(np.int32).max
                block[2:] = np.iinfo(np.int32).min
                block[:2, valid] = np.floor(coordinates[:, :2].T).astype(np.int32)
                block[2:, valid] = np.ceil(coordinates[:, 2:].T).astype(np.int32)
            bounds.flush()
            del block, bounds
            temporary.replace(indexed)
        self.sources.append((crs, data, index, np.load(indexed, mmap_mode='r')))

    def query(self, lon, lat, size):
        """Return the original road polygons in the scene's local meter coordinates."""
        kx, ky = scale(lat)
        half = size / 2
        extent = (lon - half / kx, lat - half / ky, lon + half / kx, lat + half / ky)
        clip_area = box(*extent)
        polygons = []
        for crs, data, index, (left, bottom, right, top) in self.sources:
            to_native = Transformer.from_crs(4326, crs, always_xy=True)
            to_wgs84 = Transformer.from_crs(crs, 4326, always_xy=True)
            west, south, east, north = to_native.transform_bounds(*extent)
            rows = np.flatnonzero((left <= east) & (right >= west) & (bottom <= north) & (top >= south))
            native_extent = box(west, south, east, north)
            for row in rows:
                offset = int(index[row, 0]) * 2 + 8
                end = offset + int(index[row, 1]) * 2
                geometry = record_geometry(data[offset:end], True)
                if geometry.is_empty:
                    continue
                geometry = geometry.intersection(native_extent)
                clipped = make_valid(transform(to_wgs84.transform, geometry)).intersection(clip_area)
                if clipped.area > 0:
                    polygons.append(clipped)
        return transform_geometry(union_all(polygons), projection(lon, lat), interleaved=False)
