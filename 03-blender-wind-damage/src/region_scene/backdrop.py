"""Reuse the existing aerial/DSM acquisition and terrain preparation functions."""
import math,shutil
from pathlib import Path
from runtime import CACHE,EXISTING,key,read_json,scale,write_json
import numpy as np
from scipy.interpolate import RegularGridInterpolator
import map3d_sources
SOURCE_CACHE=None
READ_CACHE=None
MISSING_DSM_PIXELS='선택 범위에 지형 자료가 없습니다. 평탄한 가상 지형으로 대체하지 않습니다.'


def prepare_terrain(config, folder):
    try:
        map3d_sources.prepare_terrain(config)
        return
    except RuntimeError as exc:
        if str(exc)!=MISSING_DSM_PIXELS:raise

    # A fractional GDAL merge window can leave an unfilled edge row or column.
    # Retry on the source raster's own grid, retaining all source elevations.
    import rasterio
    path=folder/'source_manifest.json'
    manifest=read_json(path)
    terrain=manifest['terrain']
    requested=terrain['crop_bbox_wgs84']
    with rasterio.open(terrain['files'][0]) as source:
        dx,dy=source.res
        x0,y0=source.transform.c,source.transform.f
    west,south,east,north=requested
    terrain['requested_crop_bbox_wgs84']=requested
    terrain['crop_bbox_wgs84']=[
        x0+math.floor((west-x0)/dx)*dx,
        y0+math.floor((south-y0)/dy)*dy,
        x0+math.ceil((east-x0)/dx)*dx,
        y0+math.ceil((north-y0)/dy)*dy,
    ]
    if terrain['crop_bbox_wgs84']==requested:
        raise RuntimeError(MISSING_DSM_PIXELS)
    write_json(path,manifest)
    map3d_sources.prepare_terrain(config)
    print('  DSM 원본 픽셀 격자에 맞춰 잘라내기 복구 완료',flush=True)

def prepare(lon,lat,size,offline=False):
    folder=CACHE/'backdrops'/key({'lon':lon,'lat':lat,'size':size,'v':1});folder.mkdir(parents=True,exist_ok=True)
    required=['buildings.geojson','vworld_reference.png','public_dsm_crop.npz','source_manifest.json']
    if READ_CACHE:
        old=Path(READ_CACHE)/'backdrops'/folder.name
        if all((old/f).is_file() for f in required):
            for f in required:
                if not (folder/f).exists():shutil.copyfile(old/f,folder/f)
    if not all((folder/f).exists() for f in required):
        if offline:
            raise map3d_sources.MapSourceError('VWorld 건물·항공영상 또는 Copernicus DSM 캐시가 없습니다. 온라인에서 해당 범위를 먼저 불러오세요.')
        kx,ky=scale(lat);half=size/2+35
        config=dict(longitude=lon,latitude=lat,metres_per_degree=[kx,ky],extent_local_m=[-half,-half,half,half],output_dir=str(folder))
        shared=SOURCE_CACHE or CACHE/'backdrop_sources';cache=shared/'.cache/map3d';(cache/'tiles').mkdir(exist_ok=True,parents=True);(cache/'dem').mkdir(exist_ok=True)
        # Seed only the requested old cached source files. Existing code/data is
        # read-only; all new background writes are inside this workspace.
        bbox=[lon-half/kx,lat-half/ky,lon+half/kx,lat+half/ky]
        for name in map3d_sources.dem_names([bbox[0]-.003,bbox[1]-.003,bbox[2]+.003,bbox[3]+.003]):
            old=EXISTING/'.cache/map3d/dem'/(name+'.tif');dest=cache/'dem'/old.name
            cached=Path(READ_CACHE)/'backdrop_sources/.cache/map3d/dem'/old.name if READ_CACHE else old
            if cached.exists():old=cached
            if old.exists() and not dest.exists():shutil.copyfile(old,dest)
            if SOURCE_CACHE and dest.exists():dest.touch()
        n=2**18
        def pixel(x,y):return (x+180)/360*n*256,(1-math.asinh(math.tan(math.radians(y)))/math.pi)/2*n*256
        nw,se=pixel(bbox[0],bbox[3]),pixel(bbox[2],bbox[1])
        for x in range(math.floor((nw[0]-1)/256),math.floor((se[0]+1)/256)+1):
            for y in range(math.floor((nw[1]-1)/256),math.floor((se[1]+1)/256)+1):
                name=f'18_{x}_{y}.jpg';old=EXISTING/'.cache/map3d/tiles'/name;dest=cache/'tiles'/name
                cached=Path(READ_CACHE)/'backdrop_sources/.cache/map3d/tiles'/name if READ_CACHE else old
                if cached.exists():old=cached
                if old.exists() and not dest.exists():shutil.copyfile(old,dest)
                if SOURCE_CACHE and dest.exists():dest.touch()
        api_key=map3d_sources.read_key()
        original_root=map3d_sources.ROOT
        try:
            map3d_sources.ROOT=shared
            map3d_sources.acquire(config,api_key)
        finally:map3d_sources.ROOT=original_root
        try:prepare_terrain(config,folder)
        except RuntimeError as exc:
            reason=MISSING_DSM_PIXELS if str(exc)==MISSING_DSM_PIXELS else type(exc).__name__
            raise RuntimeError('DSM 자르기 실패: '+reason) from None
    return folder

class Terrain:
    def __init__(self,path):
        with np.load(Path(path)/'public_dsm_crop.npz') as data:self.x=data['x'].copy();self.y=data['y'].copy();self.z=data['z'].copy()
        if self.y[0]>self.y[-1]:self.y=self.y[::-1];self.z=self.z[::-1,:]
        if self.x[0]>self.x[-1]:self.x=self.x[::-1];self.z=self.z[:,::-1]
        self.f=RegularGridInterpolator((self.y,self.x),self.z,bounds_error=False,fill_value=None)
        self.origin=float(self.f([[0,0]])[0])
    def sample(self,x,y):return float(self.f([[y,x]])[0])-self.origin
    def ground(self,poly):
        # A low ring quantile reduces DSM roof contamination; still an inferred
        # graphical ground level, not a surveyed terrain/height reference.
        ring=poly.buffer(15).exterior
        points=[ring.interpolate(i/16,normalized=True) for i in range(16)]
        values=[self.sample(p.x,p.y) for p in points]
        return float(np.quantile(values,.25))
    def mesh(self,extent,pitch=8):
        low,high=-extent/2,extent/2;count=max(3,int(math.ceil(extent/pitch))+1)
        xs=np.linspace(low,high,count);ys=np.linspace(low,high,count)
        vertices=[[float(x),float(y),self.sample(x,y)] for y in ys for x in xs];faces=[];uv=[]
        for j in range(count-1):
            for i in range(count-1):
                a=j*count+i;faces.append([a,a+1,a+count+1,a+count])
        uv=[[(v[0]-low)/extent,(v[1]-low)/extent] for v in vertices]
        return dict(vertices=vertices,faces=faces,uv=uv)
