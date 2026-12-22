"""Area-random Korean centers and independent 10m WorldCover water screening."""
import hashlib,json,math,random,shutil
from contextlib import ExitStack
from pathlib import Path
from urllib.request import Request,urlopen
from runtime import CACHE,key,read_json,write_json,scale
import numpy as np
from PIL import Image
import rasterio
from rasterio.windows import Window
from shapely import make_valid
from shapely.geometry import Point,shape
from shapely.ops import unary_union

BOUNDARY_API='https://www.geoboundaries.org/api/current/gbOpen/KOR/ADM0/'
WORLDCOVER='https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/'
VALID_CLASSES=[10,20,30,40,50,60,70,80,90,95,100]

def fetch_json(url):
    with urlopen(Request(url,headers={'User-Agent':'KoreanWindDamageResearch/1.0'}),timeout=30) as response:
        body=response.read(32*1024*1024+1)
    if len(body)>32*1024*1024:raise RuntimeError('Boundary JSON exceeded 32 MiB')
    return json.loads(body)

class KoreanLand:
    def __init__(self,offline=False,cache=None):
        folder=Path(cache) if cache else CACHE/'sampling/korea';folder.mkdir(parents=True,exist_ok=True)
        metadata=folder/'source.json';geometry=folder/'KOR_ADM0.geojson'
        if not metadata.exists() or not geometry.exists():
            if offline:raise RuntimeError('Offline Korean boundary cache miss')
            print('대한민국 경계 자료 준비 중',flush=True)
            meta=fetch_json(BOUNDARY_API)
            if meta.get('boundaryISO')!='KOR' or meta.get('boundaryType')!='ADM0':raise RuntimeError('Unexpected country boundary metadata')
            data=fetch_json(meta['gjDownloadURL']);write_json(geometry,data)
            write_json(metadata,dict(api=BOUNDARY_API,metadata=meta,sha256=hashlib.sha256(geometry.read_bytes()).hexdigest()))
        self.source=read_json(metadata)
        if hashlib.sha256(geometry.read_bytes()).hexdigest()!=self.source['sha256']:raise RuntimeError('Cached country boundary checksum differs')
        self.geometry=make_valid(unary_union([shape(f['geometry']) for f in read_json(geometry)['features']]))
        self.bounds=self.geometry.bounds
    def point(self,seed):
        rng=random.Random(seed);west,south,east,north=self.bounds
        # Uniform longitude and sin(latitude) gives area-uniform spherical points.
        for _ in range(10000):
            lon=rng.uniform(west,east);lat=math.degrees(math.asin(rng.uniform(math.sin(math.radians(south)),math.sin(math.radians(north)))))
            if self.geometry.contains(Point(lon,lat)):return lon,lat
        raise RuntimeError('Unable to sample inside Korean boundary')

def fraction_report(labels):
    a=np.asarray(labels)
    return dict(water_fraction=float((a==80).mean()),built_up_fraction=float((a==50).mean()),
                unknown_fraction=float((~np.isin(a,VALID_CLASSES)).mean()))

def passes_water(report,limit=.4):
    return report['unknown_fraction']==0 and report['water_fraction']<limit

class WaterScreen:
    def __init__(self,offline=False,cache=None,read_cache=None):
        self.offline=offline;self.folder=Path(cache) if cache else CACHE/'sampling/worldcover';self.folder.mkdir(parents=True,exist_ok=True)
        self.read_cache=Path(read_cache) if read_cache else None
        self.stack=ExitStack();self.datasets={};self.environment=False
    def close(self):self.stack.close()
    def sample(self,lon,lat,size):
        self.folder.mkdir(parents=True,exist_ok=True)
        signature=key(dict(lon=lon,lat=lat,size=size,water='ESA_WorldCover_2021_v200_10m',version=1))
        meta=self.folder/(signature+'.json');image=self.folder/(signature+'.png')
        if self.read_cache and (not meta.exists() or not image.exists()):
            if (self.read_cache/meta.name).is_file() and (self.read_cache/image.name).is_file():
                shutil.copyfile(self.read_cache/meta.name,meta);shutil.copyfile(self.read_cache/image.name,image)
        if meta.exists() and image.exists():
            result=read_json(meta);labels=np.array(Image.open(image))
            if list(labels.shape)!=result['grid_shape'] or hashlib.sha256(image.read_bytes()).hexdigest()!=result['image_sha256']:raise RuntimeError('Corrupt water-screen cache')
            result['label_image']=str(image)
            return result,labels
        if self.offline:raise RuntimeError('Offline water-screen cache miss')
        if not self.environment:
            self.stack.enter_context(rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_TIMEOUT=30,GDAL_HTTP_MAX_RETRY=0,CPL_VSIL_CURL_ALLOWED_EXTENSIONS='.tif'))
            self.environment=True
        n=int(math.ceil(size/10));kx,ky=scale(lat);xs=(np.arange(n)+.5)/n*size-size/2;ys=size/2-(np.arange(n)+.5)/n*size
        lons,lats=np.meshgrid(lon+xs/kx,lat+ys/ky);xx=lons.ravel();yy=lats.ravel();tiles=np.column_stack([np.floor(yy/3).astype(int)*3,np.floor(xx/3).astype(int)*3])
        labels=np.zeros(n*n,dtype=np.uint8);sources=[]
        for south,west in np.unique(tiles,axis=0):
            name=f'N{south:02d}E{west:03d}';url=WORLDCOVER+f'ESA_WorldCover_10m_2021_v200_{name}_Map.tif';sources.append(url)
            try:
                if url not in self.datasets:self.datasets[url]=self.stack.enter_context(rasterio.open(url))
                src=self.datasets[url]
                if src.crs.to_epsg()!=4326 or src.count!=1:raise RuntimeError('Unexpected WorldCover format')
                ids=np.flatnonzero((tiles[:,0]==south)&(tiles[:,1]==west));rows,cols=rasterio.transform.rowcol(src.transform,xx[ids],yy[ids])
                rows=np.asarray(rows);cols=np.asarray(cols);r0,r1=int(rows.min()),int(rows.max())+1;c0,c1=int(cols.min()),int(cols.max())+1
                if min(r0,c0)<0 or r1>src.height or c1>src.width:raise RuntimeError('Land-cover window outside tile')
                window=src.read(1,window=Window(c0,r0,c1-c0,r1-r0));labels[ids]=window[rows-r0,cols-c0]
            except Exception as exc:raise RuntimeError('WorldCover window read failed ('+name+'): '+type(exc).__name__+'; water fraction was not assumed zero') from None
        labels=labels.reshape(n,n);Image.fromarray(labels).save(image)
        result=dict(**fraction_report(labels),grid_shape=[n,n],grid_pitch_m=size/n,source='ESA WorldCover 2021 v200',water_class=80,
                    sources=sources,longitude=lon,latitude=lat,size_m=size,label_image=str(image),image_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                    limitation='Estimated from 2021 land-cover classes at approximately 10m; not current-image manual water truth. Unknown pixels are never accepted.')
        write_json(meta,result);return result,labels
