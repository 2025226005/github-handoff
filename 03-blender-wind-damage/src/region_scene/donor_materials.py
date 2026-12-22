"""Borrow facade/roof appearances from similar cached buildings, not their shape.

The small lookup is derived only from previously matched candidates; it makes no
new nationwide matches. UV atlases are rectified from source planes before reuse.
"""
import json,math,sqlite3
from pathlib import Path
from runtime import CACHE,MATCH,key,read_json,write_json
from tile_assets import material_image
import numpy as np
from PIL import Image
import cv2
from scipy.ndimage import distance_transform_edt

def roof_group(name):
    name=str(name or '')
    for group,words in [('metal',['금속','강판','아연','철판','판넬','패널','샌드위치']),('concrete',['콘크리트','슬라브','스라브']),('tile',['기와']),('slate',['슬레이트'])]:
        if any(word in name for word in words):return group
    return 'unknown'

class Donors:
    def __init__(self):self.path=CACHE/'donor_catalog.sqlite3';self.db=None
    def initialize(self):
        if self.db:return
        if not self.path.exists():
            temporary=self.path.with_suffix('.building.sqlite3')
            if temporary.exists():raise RuntimeError('Unfinished donor index exists; inspect it before rebuilding')
            db=sqlite3.connect(temporary,uri=True)
            db.execute('ATTACH DATABASE ? AS matches',((MATCH/'national_matches.sqlite3').as_uri()+'?mode=ro',))
            db.execute('ATTACH DATABASE ? AS geometry',((MATCH/'model_metadata.sqlite3').as_uri()+'?mode=ro',))
            db.execute('''CREATE TABLE donors AS SELECT l.model_key,l.source_url,l.batch_id,l.register_pk,
                json_extract(l.result_json,'$.register.mainPurpsCd') purpose,
                json_extract(l.result_json,'$.register.strctCdNm') structure,
                json_extract(l.result_json,'$.register.roofCdNm') roof,
                CAST(json_extract(l.result_json,'$.register.heit') AS REAL) registered_height,
                CAST(json_extract(l.result_json,'$.register.grndFlrCnt') AS REAL) floors,
                json_extract(m.metadata_json,'$.footprint_area_m2') area,
                json_extract(m.metadata_json,'$.bounds_enu_m[1][0]')-json_extract(m.metadata_json,'$.bounds_enu_m[0][0]') width,
                json_extract(m.metadata_json,'$.bounds_enu_m[1][1]')-json_extract(m.metadata_json,'$.bounds_enu_m[0][1]') depth,
                json_extract(m.metadata_json,'$.bounds_enu_m[1][2]')-json_extract(m.metadata_json,'$.bounds_enu_m[0][2]') mesh_height
                FROM matches.links l JOIN geometry.models m USING(model_key)
                WHERE l.register_pk IS NOT NULL AND l.status='strong_candidate' ''')
            db.execute('CREATE INDEX donors_purpose ON donors(purpose)');db.execute('CREATE INDEX donors_height ON donors(mesh_height)')
            db.commit();count=db.execute('SELECT count(*) FROM donors').fetchone()[0];db.close();temporary.replace(self.path)
            print('LOCAL_DONOR_INDEX_READY',count,'previously cached candidates; no API matching',flush=True)
        self.db=sqlite3.connect(self.path);self.db.row_factory=sqlite3.Row
    def candidates(self,properties,area,width,depth,height,exclude=None):
        self.initialize();purpose=properties.get('mainPurpsCd') or properties.get('usability') or ''
        roof=properties.get('roofCdNm','');structure=properties.get('strctCdNm','')
        params=[];where='mesh_height>2 AND area>2'
        if purpose:
            rows=self.db.execute('SELECT * FROM donors WHERE '+where+' AND purpose=? ORDER BY abs(mesh_height-?) LIMIT 500',(purpose,height)).fetchall()
        else:rows=[]
        relaxed=False
        if not rows:
            relaxed=True;rows=self.db.execute('SELECT * FROM donors WHERE '+where+' ORDER BY abs(mesh_height-?) LIMIT 500',(height,)).fetchall()
        target_group=roof_group(roof);ranked=[]
        for r in rows:
            if r['model_key']==exclude:continue
            def ratio(a,b):return abs(math.log(max(float(a or 0),.2)/max(float(b or 0),.2)))
            aspect=max(width,depth)/max(min(width,depth),.2);other=max(r['width'],r['depth'])/max(min(r['width'],r['depth']),.2)
            roof_penalty=0 if target_group=='unknown' or roof_group(r['roof'])==target_group else 3
            score=1.5*ratio(height,r['mesh_height'])+1.3*ratio(area,r['area'])+.6*ratio(aspect,other)+roof_penalty
            if structure and r['structure'] and structure!=r['structure']:score+=.7
            ranked.append(dict(r,score=score,purpose_relaxed=relaxed,roof_material_group_matches=target_group!='unknown' and roof_group(r['roof'])==target_group))
        return sorted(ranked,key=lambda x:x['score'])[:6]
    def close(self):
        if self.db:self.db.close()

def transformed_uv(tile,material,uv):
    mat=tile['gltf']['materials'][material];tex=mat.get('pbrMetallicRoughness',{}).get('baseColorTexture',{})
    t=tex.get('extensions',{}).get('KHR_texture_transform',{});scale=t.get('scale',[1,1]);off=t.get('offset',[0,0]);theta=t.get('rotation',0)
    uv=np.asarray(uv)*np.array(scale);c,s=math.cos(theta),math.sin(theta)
    return uv@np.array([[c,s],[-s,c]])+np.array(off)

def bake_plane(tile,model,kind,destination):
    groups={}
    for mesh in model['meshes']:
        image=material_image(tile,mesh['material'])
        if not image or mesh['uv'] is None:continue
        pts=np.array(mesh['vertices']);uv=transformed_uv(tile,mesh['material'],mesh['uv'])
        for face in mesh['faces']:
            tri=pts[face];cross=np.cross(tri[1]-tri[0],tri[2]-tri[0]);length=np.linalg.norm(cross)
            if length<1e-7:continue
            normal=cross/length
            if (kind=='roof' and normal[2]<.6) or (kind=='facade' and abs(normal[2])>.2):continue
            if np.any(uv[face]<-.001) or np.any(uv[face]>1.001):continue
            signature=(mesh['material'],*np.round(normal,1),round(float(normal@tri[0]),1))
            groups.setdefault(signature,[]).append((tri,uv[face],normal,length/2,image))
    if not groups:return None
    triangles=max(groups.values(),key=lambda ts:sum(t[3] for t in ts));normal=triangles[0][2]
    u=np.cross(normal,np.array([0.,0.,1.]))
    if np.linalg.norm(u)<.01:u=np.array([1.,0.,0.])
    u=u/np.linalg.norm(u);v=np.cross(normal,u);v=v/np.linalg.norm(v)
    if kind=='facade' and v[2]<0:u=-u;v=-v
    allpts=np.vstack([t[0] for t in triangles]);coords=np.column_stack([allpts@u,allpts@v]);lo=coords.min(0);hi=coords.max(0);extent=hi-lo
    if min(extent)<.1:return None
    size=np.maximum(32,np.round(extent/max(extent)*512)).astype(int);width,height=map(int,size)
    canvas=np.zeros((height,width,3),np.uint8);filled=np.zeros((height,width),np.uint8)
    images={}
    for tri,tex,n,a,path in triangles:
        if path not in images:images[path]=np.array(Image.open(path).convert('RGB'))
        image=images[path];ih,iw=image.shape[:2]
        # glTF UV origin is at the image's top-left, as is this decoded array.
        source=np.column_stack([tex[:,0]*(iw-1),tex[:,1]*(ih-1)]).astype('float32')
        local=np.column_stack([tri@u,tri@v]);dest=(local-lo)/extent
        dest=np.column_stack([dest[:,0]*(width-1),(1-dest[:,1])*(height-1)]).astype('float32')
        a,b=source[1]-source[0],source[2]-source[0]
        if abs(a[0]*b[1]-a[1]*b[0])<.05:continue
        matrix=cv2.getAffineTransform(source,dest);warped=cv2.warpAffine(image,matrix,(width,height),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        mask=np.zeros((height,width),np.uint8);cv2.fillConvexPoly(mask,np.round(dest).astype('int32'),255)
        select=mask>0;canvas[select]=warped[select];filled[select]=255
    coverage=float((filled>0).mean())
    if coverage<.4:return None
    empty=filled==0
    if empty.any():indices=distance_transform_edt(empty,return_distances=False,return_indices=True);canvas[empty]=canvas[indices[0][empty],indices[1][empty]]
    Image.fromarray(canvas).save(destination)
    return dict(image=str(destination),width_m=float(extent[0]),height_m=float(extent[1]),source_plane_coverage=coverage,
                approximation='largest textured coplanar source surface rectified; unfilled borders nearest-filled')

def borrow(assets,candidate):
    path=CACHE/'donor_surfaces'/key({'model':candidate['model_key'],'version':2});path.mkdir(exist_ok=True,parents=True)
    meta=path/'surfaces.json'
    if meta.exists():return read_json(meta)
    tile,model=assets.model(candidate['source_url'],candidate['batch_id'])
    facade=bake_plane(tile,model,'facade',path/'facade.png');roof=bake_plane(tile,model,'roof',path/'roof.png')
    if not facade and not roof:return None
    result=dict(facade=facade,roof=roof,donor=candidate,
                source_identity_status='previous automatic registry candidate, not independently confirmed',
                texture_usage='borrowed appearance only; target building shape retained')
    write_json(meta,result);return result
