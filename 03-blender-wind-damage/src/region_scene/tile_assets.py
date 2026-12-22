"""Load only requested original tiles, and bind their materials to local atlases."""
import gzip,hashlib,json,math,os,shutil,sqlite3,subprocess
from pathlib import Path
from urllib.parse import urlsplit
from runtime import ROOT,CACHE,TEXTURES,MATCH,key,read_json,write_json
from model_geometry import extract,LocalReader
from harvest_model_metadata import RangeReader,Halt
from PIL import Image
READ_CACHE=None

class Assets:
    def __init__(self,offline=False):
        self.offline=offline;self.tile_memory={};self.network_tiles=0;self.cache_hits=0;self.decoded_images=0
        self.db=sqlite3.connect((TEXTURES/'download.sqlite3').as_uri()+'?mode=ro',uri=True);self.db.row_factory=sqlite3.Row
        self.known={e['url']:e['file'] for e in read_json(ROOT/'data/elcity_texture/converted_entries.json')}
        self.cache=CACHE/'tiles';self.cache.mkdir(exist_ok=True);self.images=CACHE/'images';self.images.mkdir(exist_ok=True)
    def close(self):self.db.close()
    def tile(self,url):
        if url in self.tile_memory:return self.tile_memory[url]
        ident=key({'source':url,'mesh_version':1});file=self.cache/(ident+'.json.gz')
        if not file.exists() and READ_CACHE:
            old=Path(READ_CACHE)/'tiles'/file.name
            if old.is_file():shutil.copyfile(old,file)
        if file.exists():
            with gzip.open(file,'rt',encoding='utf-8') as f:data=json.load(f)
            self.cache_hits+=1
        else:
            p=urlsplit(url)
            if p.scheme!='https' or p.netloc!='cdn.vworld.kr' or p.query or p.fragment:raise ValueError('Unapproved model source')
            local=ROOT/self.known[url] if url in self.known else None
            if local and local.exists():reader=LocalReader(local)
            else:
                if self.offline:raise RuntimeError('Offline model cache miss')
                reader=RangeReader(url);self.network_tiles+=1
            try:
                data=extract(reader,include_mesh=True);data['source_url']=url
                data['source_bytes']=reader.total;data['source_etag']=getattr(reader,'validator',None)
            finally:reader.close()
            tmp=file.with_suffix('.tmp')
            with gzip.open(tmp,'wt',encoding='utf-8') as f:json.dump(data,f,separators=(',',':'))
            tmp.replace(file)
        self.bind_images(data)
        self.tile_memory[url]=data;return data
    def bind_images(self,data):
        jobs=[];pending=[];paths={};statuses={}
        for i,image in enumerate(data['gltf']['images']):
            row=self.db.execute('SELECT a.* FROM texture_sources s JOIN texture_assets a USING(sha256) WHERE s.url=? AND s.image_index=?',(data['source_url'],i)).fetchone()
            if row is None:
                statuses[i]='not_in_downloaded_atlas_index';continue
            expected=None
            if 'bufferView' in image:expected=data['gltf']['bufferViews'][image['bufferView']]['byteLength']
            if expected is not None and expected!=row['bytes']:
                statuses[i]='source_image_length_changed';continue
            source=TEXTURES/row['path'].replace('\\', '/')
            if not source.is_file() or source.stat().st_size!=row['bytes']:
                statuses[i]='local_atlas_missing_or_wrong_size';continue
            dest=self.images/(row['sha256']+'.png')
            if not dest.exists() and READ_CACHE:
                old=Path(READ_CACHE)/'images'/dest.name
                if old.is_file():shutil.copyfile(old,dest)
            if not dest.exists():
                if hashlib.sha256(source.read_bytes()).hexdigest()!=row['sha256']:raise RuntimeError('Downloaded texture checksum mismatch')
                if row['mime']=='image/ktx2':
                    job=dict(input=str(source),rgba=str(dest.with_suffix('.rgba')),info=str(dest.with_suffix('.info.json')))
                    jobs.append(job);pending.append((job,dest))
                else:
                    with Image.open(source) as im:im.convert('RGBA').save(dest)
                    self.decoded_images+=1
            paths[i]=str(dest);statuses[i]='downloaded_source_url_and_image_index; byte_length_checked'
        if jobs:
            file=self.images/('jobs_'+key(jobs)[:16]+'.json');write_json(file,jobs)
            node=shutil.which('node')
            if node is None and os.name == 'nt':
                bundled_node = Path(os.environ.get('ProgramFiles', 'C:/Program Files')) / 'nodejs/node.exe'
                if bundled_node.is_file():
                    node = str(bundled_node)
            if node is None:
                raise RuntimeError('KTX2 텍스처를 읽을 Node.js를 PATH에 설치하세요.')
            result=subprocess.run([node,str(Path(__file__).with_name('decode_textures.cjs')),str(file)],capture_output=True,text=True)
            if result.returncode:raise RuntimeError('Local KTX2 decoding failed: '+result.stderr[-250:])
            for job,dest in pending:
                info=read_json(job['info']);rgba=Path(job['rgba']);im=Image.frombytes('RGBA',(info['width'],info['height']),rgba.read_bytes());im.save(dest);rgba.unlink();self.decoded_images+=1
        data['local_images']={str(k):v for k,v in paths.items()};data['image_binding_status']={str(k):v for k,v in statuses.items()}
    def model(self,url,batch):
        tile=self.tile(url)
        model=next((m for m in tile['models'] if m['batch_id']==batch),None)
        if model is None:raise RuntimeError('Requested batch absent from source tile')
        return tile,model

def material_image(tile,material):
    mats=tile['gltf']['materials']
    if material>=len(mats):return None
    mat=mats[material];tex=mat.get('pbrMetallicRoughness',{}).get('baseColorTexture')
    if not tex or tex.get('texCoord',0)!=0:return None
    texture=tile['gltf']['textures'][tex['index']]
    source=texture.get('extensions',{}).get('KHR_texture_basisu',{}).get('source',texture.get('source'))
    return tile['local_images'].get(str(source))
