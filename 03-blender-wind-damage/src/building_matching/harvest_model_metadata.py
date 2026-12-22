"""Resumable building metadata harvest, separate from the texture downloader.

Fetches bounded CDN byte ranges; keeps 2D footprints/identity only, never textures
or reusable 3D meshes. The initial 8-KiB prefix can overlap image bytes in tiny
tiles. If the CDN returns HTTP 200, at most 32 MiB of temporary source data is
accepted and discarded. No image is decoded or saved. Catalog URLs only.
"""
import argparse,hashlib,json,math,re,sqlite3,time,shutil
from datetime import datetime,timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request,build_opener,ProxyHandler
from urllib.parse import urlsplit
from model_geometry import extract
from title_index import OUT

class Halt(Exception):pass

class RangeReader:
    last_request=0.
    def __init__(self,url):
        p=urlsplit(url)
        if p.scheme!='https' or p.netloc!='cdn.vworld.kr' or not p.path.startswith('/TDServer/services/map4/TG9ENA/') or p.query or p.fragment:
            raise ValueError('URL outside indexed LoD4 source')
        self.url=url;self.cache=[];self.total=None;self.network=0;self.requests=0;self.validator=None;self.full_response_fallbacks=0
        self._get(0,8192,initial=True)
    def _get(self,start,count,initial=False):
        if count>32*1024**2:raise ValueError('Geometry range exceeded 32 MiB bound')
        time.sleep(max(0,.55-(time.monotonic()-RangeReader.last_request)));RangeReader.last_request=time.monotonic()
        headers={'Range':f'bytes={start}-{start+count-1}','Accept-Encoding':'identity','User-Agent':'BuildingIdentityMetadata/1.0'}
        if self.validator:headers['If-Match']=self.validator
        try:
            with build_opener(ProxyHandler({})).open(Request(self.url,headers=headers),timeout=25) as response:
                if response.status==200:
                    size=int(response.headers.get('Content-Length',0))
                    if not 28<=size<=32*1024**2:raise ValueError('Whole-response fallback outside 32 MiB bound')
                    etag=response.headers.get('ETag')
                    if self.total is not None and self.total!=size:raise ValueError('Source length changed')
                    if self.validator and etag!=self.validator:raise ValueError('Source validator changed')
                    body=response.read(size+1)
                    if len(body)!=size or not body.startswith(b'b3dm'):raise ValueError('Invalid whole-response fallback')
                    self.total=size;self.cache.append((0,body));self.network+=len(body);self.requests+=1;self.full_response_fallbacks+=1
                    if etag and not etag.startswith('W/'):self.validator=etag
                    return
                if response.status!=206:raise ValueError('Unexpected CDN response status')
                m=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',response.headers.get('Content-Range',''))
                if not m:raise ValueError('Missing or invalid Content-Range')
                lo,hi,total=map(int,m.groups());expected=min(start+count-1,total-1)
                if lo!=start or hi!=expected or (self.total is not None and self.total!=total):raise ValueError('Source range/length changed')
                if response.headers.get('Content-Encoding','identity')!='identity':raise ValueError('Encoded Range response unsupported')
                etag=response.headers.get('ETag')
                if self.validator and etag!=self.validator:raise ValueError('Source validator changed')
                if etag and not etag.startswith('W/'):self.validator=etag
                self.total=total;body=response.read(hi-lo+2)
                if len(body)!=hi-lo+1:raise ValueError('Truncated Range response')
                self.network+=len(body);self.requests+=1;self.cache.append((start,body))
        except HTTPError as e:
            if e.code in [401,403,429]:raise Halt(f'HTTP {e.code}; metadata harvest stopped') from None
            raise ValueError(f'HTTP {e.code}') from None
    def read(self,start,count):
        if count==0:return b''
        if start<0 or start+count>self.total:raise ValueError('Read beyond source tile')
        for lo,body in self.cache:
            if start>=lo and start+count<=lo+len(body):return body[start-lo:start-lo+count]
        self._get(start,count)
        lo,body=self.cache[-1]
        return body[start-lo:start-lo+count]
    def close(self):self.cache.clear()

def to_wgs_geometry(geom,origin):
    # Horizontal ENU projection at tile RTC; preserve approximate 2D footprint
    # with a local ellipsoidal scale. A building is at most a few hundred metres
    # from its own tile centre. Vertical extent is not part of identity scoring.
    from shapely.geometry import shape,mapping
    from shapely.ops import transform
    lon,lat,h=origin;phi=math.radians(lat);a=6378137.;e2=6.69437999014e-3
    n=a/math.sqrt(1-e2*math.sin(phi)**2);m=a*(1-e2)/(1-e2*math.sin(phi)**2)**1.5
    kx=math.pi/180*(n+h)*math.cos(phi);ky=math.pi/180*(m+h)
    def convert(x,y,z=None):
        try:return [lon+v/kx for v in x],[lat+v/ky for v in y]
        except TypeError:return lon+x/kx,lat+y/ky
    return mapping(transform(convert,shape(geom)))

def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('--limit',type=int)
    parser.add_argument('--retry-transient',action='store_true',help='Retry recorded transport failures; never retry access denials')
    parser.add_argument('--nationwide',action='store_true',help='All catalog leaf tiles; default is Elcity +/-700m')
    args=parser.parse_args();OUT.mkdir(exist_ok=True,parents=True)
    db=sqlite3.connect(OUT/'model_metadata.sqlite3');db.row_factory=sqlite3.Row
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('CREATE TABLE IF NOT EXISTS harvest_tiles(url TEXT PRIMARY KEY,state TEXT,region TEXT,models INTEGER,requests INTEGER,network_bytes INTEGER,source_bytes INTEGER,error TEXT,updated_utc TEXT)')
    db.execute('CREATE TABLE IF NOT EXISTS models(model_key TEXT PRIMARY KEY,tile_url TEXT,batch_id INTEGER,source_model_id TEXT,td_id TEXT,source_pnu TEXT,footprint_wgs84 TEXT,metadata_json TEXT)')
    db.execute('CREATE INDEX IF NOT EXISTS models_tile ON models(tile_url)')
    catalog=sqlite3.connect((OUT/'model_catalog.sqlite3').as_uri()+'?mode=ro',uri=True);catalog.row_factory=sqlite3.Row
    clause='is_leaf=1';params=[]
    if not args.nationwide:
        b=[129.1701-700/91109.6,35.16046-700/110943.5,129.1701+700/91109.6,35.16046+700/110943.5]
        clause+=' AND east>=? AND west<=? AND north>=? AND south<=?';params=[b[0],b[2],b[1],b[3]]
    total=catalog.execute('SELECT count(*) FROM tiles WHERE '+clause,params).fetchone()[0]
    processed=0;started=time.monotonic();scope='nationwide_leaf_tiles' if args.nationwide else 'elcity_leaf_tiles'
    def status(phase,detail=None):
        counts=dict(db.execute('SELECT state,count(*) FROM harvest_tiles GROUP BY state'))
        result=dict(phase=phase,scope=scope,scope_target_tiles=total,
            scope_is_not_all_LOD_variants=True,states_all_scopes=counts,
            model_records=db.execute('SELECT count(*) FROM models').fetchone()[0],
            network_bytes=db.execute('SELECT coalesce(sum(network_bytes),0) FROM harvest_tiles').fetchone()[0],
            requests=db.execute('SELECT coalesce(sum(requests),0) FROM harvest_tiles').fetchone()[0],
            models_matched_to_register=False,mesh_files_retained=False,texture_collector_untouched=True,
            updated_utc=datetime.now(timezone.utc).isoformat(),detail=detail)
        p=OUT/'metadata_progress.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(p)
    status('harvesting')
    try:
        for tile in catalog.execute('SELECT * FROM tiles WHERE '+clause+' ORDER BY region,url',params):
            prior=db.execute('SELECT state,error FROM harvest_tiles WHERE url=?',(tile['url'],)).fetchone()
            if prior and not (args.retry_transient and prior['state']=='failed' and str(prior['error']).startswith(('URLError:','TimeoutError:','ConnectionError:','ValueError: CDN did not honor Range;'))):continue
            if args.limit is not None and processed>=args.limit:break
            if (OUT/'STOP_METADATA').exists():raise Halt('Stopped by local STOP_METADATA marker')
            if shutil.disk_usage(OUT).free<50*1024**3:raise Halt('50 GiB free-space reserve reached')
            reader=None;error=None;data=None
            try:
                reader=RangeReader(tile['url']);data=extract(reader)
                for m in data['models']:
                    attrs=m['attributes'];geom=to_wgs_geometry(m['footprint'],data['origin_wgs84']);key=tile['url']+'#'+str(m['batch_id'])
                    payload=dict(m,origin_wgs84=data['origin_wgs84'],tile_centre_wgs84=data['tile_centre_wgs84'],
                                 full_response_fallbacks=reader.full_response_fallbacks,images_decoded_or_retained=False,
                                 source_etag=reader.validator,source_bytes=reader.total)
                    db.execute('INSERT OR REPLACE INTO models VALUES(?,?,?,?,?,?,?,?)',
                        (key,tile['url'],m['batch_id'],attrs.get('MODEL_ID') or attrs.get('MODEL_NAME'),attrs.get('TD_ID'),attrs.get('PNU_NO'),json.dumps(geom,separators=(',',':')),json.dumps(payload,separators=(',',':'))))
            except Halt:raise
            except Exception as e:
                db.rollback();error=type(e).__name__+': '+str(e)[:180]
            stamp=datetime.now(timezone.utc).isoformat()
            db.execute('INSERT OR REPLACE INTO harvest_tiles VALUES(?,?,?,?,?,?,?,?,?)',
                (tile['url'],'failed' if error else 'done',tile['region'],len(data['models']) if data and not error else 0,
                 reader.requests if reader else 0,reader.network if reader else 0,reader.total if reader else None,error,stamp));db.commit()
            if reader:reader.close()
            processed+=1
            if processed%5==0:
                status('harvesting');print('METADATA_TILES',processed,'elapsed',round(time.monotonic()-started,1),flush=True)
        status('batch_complete');print('METADATA_BATCH_COMPLETE',processed,flush=True)
    except Halt as e:
        db.rollback();status('stopped',str(e));print('METADATA_STOPPED',str(e),flush=True)
    finally:catalog.close();db.close()

if __name__=='__main__':run()
