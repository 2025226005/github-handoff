"""Paths and source snapshots for bounded region generation; no national workers."""
import hashlib,json,math,os,sys,time
from datetime import datetime
from itertools import count
from pathlib import Path
SOURCE=Path(__file__).resolve().parents[1]
ROOT=SOURCE.parent
EXISTING=SOURCE/'map3d'
MAP_INPUTS=ROOT/'data/map'
for path in [SOURCE/'building_matching',SOURCE/'typhoon_building',EXISTING]:
    sys.path.insert(0,str(path))
CACHE=ROOT/'data/region_cache';CACHE.mkdir(exist_ok=True,parents=True)
MATCH=ROOT/'data/building_matching';TEXTURES=ROOT/'data/vworld_national_lod4'
VERSION='region_scene_v7_damage_detail'

def new_run_folder(parent):
    parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y_%m_%d_%H-%M')
    for index in count(1):
        folder = parent / (stamp if index == 1 else f'{stamp}_{index:02d}')
        try:
            folder.mkdir()
        except FileExistsError:
            continue
        return folder

def make_result_folders(out):
    for name in ('images', 'masks', 'json'):
        (out/name).mkdir(parents=True, exist_ok=True)

def result_json_dir(out):
    return out/'json' if (out/'json').is_dir() else out

def read_json(path):
    with Path(path).open(encoding='utf-8') as f:return json.load(f)

def write_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
    for attempt in range(7):
        try:tmp.replace(path);return
        except PermissionError:
            if attempt==6:raise
            time.sleep(.05*2**attempt)

def key(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def scale(latitude):
    phi=math.radians(latitude);a=6378137.;e2=6.69437999014e-3;den=1-e2*math.sin(phi)**2
    return math.pi/180*a/math.sqrt(den)*math.cos(phi),math.pi/180*a*(1-e2)/den**1.5

def projection(lon,lat):
    kx,ky=scale(lat)
    def project(x,y,z=None):
        try:return [(v-lon)*kx for v in x],[(v-lat)*ky for v in y]
        except TypeError:return (x-lon)*kx,(y-lat)*ky
    return project

def source_snapshot():
    return dict(pipeline=VERSION,register=read_json(MATCH/'title_index_summary.json')['source_sha256'],
                texture_count=read_json(TEXTURES/'progress.json')['unique_texture_files'],
                catalog_mtime_ns=(MATCH/'model_catalog.sqlite3').stat().st_mtime_ns)
