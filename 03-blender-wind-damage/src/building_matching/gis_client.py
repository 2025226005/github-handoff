"""Small, paginated, credential-redacted VWorld GIS cache shared by match jobs."""
import hashlib,json,re,sys,time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request,urlopen
from urllib.parse import urlencode
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / 'map3d'))
from map3d_sources import read_key

class GisFailure(Exception):
    def __str__(self):
        detail=super().__str__()
        return f'VWorld 건물 상세정보(LT_C_BLDGINFO)를 불러오지 못했습니다 ({detail}). 키, 이용 권한, 호출 한도 또는 저장 자료를 확인하세요.'

class GisClient:
    def __init__(self,cache,offline=False):
        self.cache=Path(cache);self.cache.mkdir(parents=True,exist_ok=True);self.key=None;self.last=0.;self.offline=offline
    def window(self,layer,bounds,cache_key):
        features={};page=1;count=0;total=None;pages=[];source_ids=[]
        while True:
            file=self.cache/f'{cache_key}_p{page}.json'
            if file.exists():data=json.loads(file.read_text(encoding='utf-8'))
            else:
                if self.offline:raise GisFailure('Offline GIS cache miss: '+cache_key)
                if self.key is None:self.key=read_key()
                time.sleep(max(0,.65-(time.monotonic()-self.last)));self.last=time.monotonic()
                params=dict(service='data',version='2.0',request='GetFeature',data=layer,format='json',size=100,page=page,
                            geomFilter='BOX('+','.join(map(str,bounds))+')',crs='EPSG:4326',domain='localhost',geometry='true',attribute='true',key=self.key)
                try:
                    with urlopen(Request('https://api.vworld.kr/req/data?'+urlencode(params),headers={'Referer':'http://localhost/','User-Agent':'BuildingIdentityResearch/1.0'}),timeout=30) as response:body=response.read(16*1024*1024+1)
                    if len(body)>16*1024*1024:raise GisFailure('GIS response exceeded 16 MiB')
                    data=json.loads(body.decode('utf-8'))
                except HTTPError as e:raise GisFailure(f'GIS HTTP {e.code}; stopped without automatic retry') from None
                except Exception as e:raise GisFailure('GIS transport/parser failure: '+type(e).__name__) from None
                data=json.loads(json.dumps(data,ensure_ascii=False).replace(self.key,'[REDACTED]'))
                # Save successful responses only; an authorization/rate-limit
                # response must not masquerade as a durable empty geometry cell.
                if data.get('response',{}).get('status') not in ['OK','NOT_FOUND']:
                    code=str(data.get('response',{}).get('error',{}).get('code',''))
                    safe_code=code if re.fullmatch(r'[A-Za-z0-9_-]{1,64}',code) else 'unknown'
                    raise GisFailure('GIS service error: '+safe_code)
                tmp=file.with_suffix('.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False),encoding='utf-8');tmp.replace(file)
            r=data.get('response',{})
            if r.get('status') not in ['OK','NOT_FOUND']:raise GisFailure('Cached GIS service error')
            fs=r.get('result',{}).get('featureCollection',{}).get('features',[])
            reported=int(r.get('record',{}).get('total',0));total=reported if total is None else total
            if reported!=total:raise GisFailure('GIS total changed across pages')
            count+=len(fs);pages.append(str(file))
            for f in fs:
                source_ids.append(f.get('id'))
                canonical=json.dumps({k:f.get(k) for k in ['geometry','properties']},sort_keys=True,ensure_ascii=False)
                ident=hashlib.sha256(canonical.encode()).hexdigest()
                if ident not in features:features[ident]=dict(f,bridge_key=ident,source_feature_ids=[])
                features[ident]['source_feature_ids'].append(f.get('id'))
            page_total=int(r.get('page',{}).get('total',1))
            if page>=page_total:break
            if not fs or page>=100:raise GisFailure('GIS page traversal exceeded bounded cell limit')
            page+=1
        if count!=total:raise GisFailure('GIS pages incomplete')
        # Different source rows can legitimately have identical geometry and
        # attributes. Page coverage concerns source IDs, not deduplicated shapes.
        if all(source_ids) and len(set(source_ids))!=count:raise GisFailure('GIS pages contain duplicate source IDs')
        return dict(type='FeatureCollection',features=list(features.values()),bounds_wgs84=bounds,
                    layer=layer,total=total,received=count,unique_geometry_attribute_records=len(features),pages=pages,complete=True)
