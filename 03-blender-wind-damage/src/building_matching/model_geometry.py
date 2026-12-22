"""Read original b3dm building identity and horizontal geometry, without images.

Uses the installed Blender Draco library through its documented local bindings.
No Blender UI/import, texture transcoding, or persistent source mesh is required.
Only referenced triangles contribute to each batch; nodes and glTF axis conversion
are applied before the RTC ECEF offset. Unknown formats fail closed.
"""
import ctypes as C
import json,math,os,struct,sys
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon,mapping
from shapely.ops import unary_union

_dll=None
DTYPES={5120:'i1',5121:'u1',5122:'<i2',5123:'<u2',5125:'<u4',5126:'<f4'}
WIDTHS={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}

def library():
    global _dll
    if _dll is not None:return _dll
    # Handle retained for DLL dependencies for the lifetime of the process.
    global _dll_directory
    from make_map3d import find_blender
    blender_dir = Path(find_blender()).resolve().parent
    library_name = {'win32': 'extern_draco.dll', 'linux': 'libextern_draco.so',
                    'darwin': 'libextern_draco.dylib'}.get(sys.platform)
    if library_name is None:
        raise RuntimeError(f'이 플랫폼의 Blender Draco 라이브러리를 지원하지 않습니다: {sys.platform}')
    override = os.environ.get('BLENDER_DRACO_LIBRARY')
    if override:
        library_path = Path(override).expanduser().resolve()
        if not library_path.is_file():
            raise RuntimeError(f'BLENDER_DRACO_LIBRARY 파일을 찾을 수 없습니다: {library_path}')
    else:
        roots = (blender_dir, blender_dir.parent / 'share' / 'blender')
        patterns = (f'*/scripts/addons*/io_scene_gltf2/{library_name}',
                    f'scripts/addons*/io_scene_gltf2/{library_name}')
        library_path = next((path for root in roots for pattern in patterns
                             for path in sorted(root.glob(pattern))
                             if path.is_file()), None)
        if library_path is None:
            raise RuntimeError(f'Blender Draco 라이브러리 {library_name}을 찾을 수 없습니다. '
                               'Draco가 포함된 Blender를 사용하거나 BLENDER_DRACO_LIBRARY를 지정하세요.')
    if os.name == 'nt':
        _dll_directory = os.add_dll_directory(str(blender_dir))
    try:
        d = C.CDLL(str(library_path))
    except OSError as error:
        raise RuntimeError(f'Blender Draco 라이브러리를 열 수 없습니다: {library_path} · {error}') from error
    specs={
        'decoderCreate':(C.c_void_p,[]),'decoderRelease':(None,[C.c_void_p]),
        'decoderDecode':(C.c_bool,[C.c_void_p,C.c_void_p,C.c_size_t]),
        'decoderReadAttribute':(C.c_bool,[C.c_void_p,C.c_uint32,C.c_size_t,C.c_char_p]),
        'decoderGetAttributeByteLength':(C.c_size_t,[C.c_void_p,C.c_uint32]),
        'decoderCopyAttribute':(None,[C.c_void_p,C.c_uint32,C.c_void_p]),
        'decoderReadIndices':(C.c_bool,[C.c_void_p,C.c_size_t]),
        'decoderGetIndicesByteLength':(C.c_size_t,[C.c_void_p]),
        'decoderCopyIndices':(None,[C.c_void_p,C.c_void_p]),
    }
    for name,(result,args) in specs.items():
        getattr(d,name).restype=result;getattr(d,name).argtypes=args
    _dll=d;return d

def node_matrix(node):
    if 'matrix' in node:return np.array(node['matrix'],dtype='float64').reshape(4,4,order='F')
    t=node.get('translation',[0,0,0]);s=node.get('scale',[1,1,1]);x,y,z,w=node.get('rotation',[0,0,0,1])
    rot=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                  [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                  [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
    m=np.eye(4);m[:3,:3]=rot@np.diag(s);m[:3,3]=t;return m

def ecef_origin(lon,lat,h=0):
    lon,lat=map(math.radians,[lon,lat]);a=6378137.;e2=6.69437999014e-3
    n=a/math.sqrt(1-e2*math.sin(lat)**2)
    pos=np.array([(n+h)*math.cos(lat)*math.cos(lon),(n+h)*math.cos(lat)*math.sin(lon),(n*(1-e2)+h)*math.sin(lat)])
    axes=np.array([[-math.sin(lon),math.cos(lon),0],[-math.sin(lat)*math.cos(lon),-math.sin(lat)*math.sin(lon),math.cos(lat)],
                   [math.cos(lat)*math.cos(lon),math.cos(lat)*math.sin(lon),math.sin(lat)]])
    return pos,axes

def ecef_wgs84(p):
    x,y,z=p;a=6378137.;e2=6.69437999014e-3;lon=math.atan2(y,x);r=math.hypot(x,y);lat=math.atan2(z,r*(1-e2))
    for _ in range(10):
        n=a/math.sqrt(1-e2*math.sin(lat)**2);h=r/math.cos(lat)-n;lat=math.atan2(z,r*(1-e2*n/(n+h)))
    return math.degrees(lon),math.degrees(lat),h

class LocalReader:
    def __init__(self,path):self.f=Path(path).open('rb');self.total=Path(path).stat().st_size
    def read(self,start,count):
        self.f.seek(start);b=self.f.read(count)
        if len(b)!=count:raise ValueError('Truncated local tile')
        return b
    def close(self):self.f.close()

def extract(reader,origin=None,include_mesh=False):
    header=reader.read(0,28)
    if header[:4]!=b'b3dm':raise ValueError('Only b3dm is currently supported')
    _,version,total,fj,fb,bj,bb=struct.unpack('<4s6I',header)
    if version!=1 or total!=reader.total:raise ValueError('Invalid b3dm length/version')
    if fj+fb+bj+bb>8*1024**2:raise ValueError('Oversized b3dm metadata')
    base=28+fj+fb+bj+bb
    meta=reader.read(28,base-28+20)
    feature=json.loads(meta[:fj].decode().strip(' \0\r\n')) if fj else {}
    batch=json.loads(meta[fj+fb:fj+fb+bj].decode().strip(' \0\r\n')) if bj else {}
    magic,version,glbsize,jlen,jkind=struct.unpack_from('<4s4I',meta,base-28)
    if magic!=b'glTF' or version!=2 or jkind!=0x4e4f534a or jlen>8*1024**2:raise ValueError('Unsupported GLB header')
    chunk=reader.read(base+20,jlen+8);doc=json.loads(chunk[:jlen]);binlen,kind=struct.unpack_from('<II',chunk,jlen)
    if kind!=0x004e4942 or base+28+jlen+binlen>total:raise ValueError('Invalid BIN chunk')
    if doc.get('animations') or doc.get('skins'):raise ValueError('Animated/skinned tiles unsupported')
    rtc=feature.get('RTC_CENTER')
    if not isinstance(rtc,list) or len(rtc)!=3:raise ValueError('Missing explicit RTC_CENTER')
    if math.sqrt(sum(v*v for v in rtc))<6000000:raise ValueError('RTC is not an absolute ECEF centre')
    centre=ecef_wgs84(rtc)
    if origin is None:origin=centre
    origin_xyz,axes=ecef_origin(*origin)
    binbase=base+28+jlen;views={}
    def view(index):
        if index not in views:
            v=doc['bufferViews'][index]
            if v.get('buffer',0)!=0 or doc['buffers'][0].get('uri'):raise ValueError('External buffers unsupported')
            offset=v.get('byteOffset',0);length=v['byteLength']
            if offset+length>binlen:raise ValueError('Buffer view outside binary chunk')
            views[index]=reader.read(binbase+offset,length)
        return views[index]
    def accessor(index):
        a=doc['accessors'][index]
        if a.get('sparse') or a.get('normalized'):raise ValueError('Sparse/normalized geometry accessor unsupported')
        v=doc['bufferViews'][a['bufferView']];dtype=np.dtype(DTYPES[a['componentType']]);width=WIDTHS[a['type']]
        stride=v.get('byteStride',width*dtype.itemsize)
        return np.ndarray((a['count'],width),dtype=dtype,buffer=view(a['bufferView']),offset=a.get('byteOffset',0),strides=(stride,dtype.itemsize)).copy()
    def primitive_arrays(p):
        ext=p.get('extensions',{}).get('KHR_draco_mesh_compression')
        if ext:
            d=library();decoder=d.decoderCreate();compressed=view(ext['bufferView'])
            try:
                if not d.decoderDecode(decoder,compressed,len(compressed)):raise ValueError('Draco decode failed')
                attrs={}
                for name in (['POSITION','_BATCHID','TEXCOORD_0'] if include_mesh else ['POSITION','_BATCHID']):
                    if name not in p['attributes']:continue
                    a=doc['accessors'][p['attributes'][name]];unique=ext['attributes'][name]
                    if not d.decoderReadAttribute(decoder,unique,a['componentType'],a['type'].encode()):raise ValueError('Draco attribute failed')
                    n=d.decoderGetAttributeByteLength(decoder,unique);buf=C.create_string_buffer(n);d.decoderCopyAttribute(decoder,unique,buf)
                    attrs[name]=np.frombuffer(buf.raw,dtype=DTYPES[a['componentType']]).reshape(-1,WIDTHS[a['type']]).copy()
                a=doc['accessors'][p['indices']]
                if not d.decoderReadIndices(decoder,a['componentType']):raise ValueError('Draco index failed')
                buf=C.create_string_buffer(d.decoderGetIndicesByteLength(decoder));d.decoderCopyIndices(decoder,buf)
                indices=np.frombuffer(buf.raw,dtype=DTYPES[a['componentType']]).copy()
                return attrs,indices
            finally:d.decoderRelease(decoder)
        attrs={k:accessor(v) for k,v in p['attributes'].items() if k in (['POSITION','_BATCHID','TEXCOORD_0'] if include_mesh else ['POSITION','_BATCHID'])}
        indices=accessor(p['indices']).ravel() if 'indices' in p else np.arange(len(attrs['POSITION']))
        return attrs,indices
    # glTF Y-up -> z-up ECEF-relative axes, matching Blender's glTF importer.
    axis=np.array([[1,0,0,0],[0,0,-1,0],[0,1,0,0],[0,0,0,1]],dtype='float64')
    scenes=doc.get('scenes',[])
    roots=scenes[doc.get('scene',0)]['nodes'] if scenes else [i for i in range(len(doc['nodes'])) if not any(i in n.get('children',[]) for n in doc['nodes'])]
    parts={};active=set()
    def visit(i,parent):
        if i in active:raise ValueError('Cycle in glTF scene')
        active.add(i);node=doc['nodes'][i];matrix=parent@node_matrix(node)
        if 'mesh' in node:
            for p in doc['meshes'][node['mesh']]['primitives']:
                if p.get('mode',4)!=4:raise ValueError('Non-triangle primitive unsupported')
                attrs,indices=primitive_arrays(p);pos=attrs['POSITION'].astype('float64')
                if len(indices)%3 or np.any(indices>=len(pos)):raise ValueError('Invalid triangles')
                bid=attrs.get('_BATCHID')
                if bid is None:
                    if feature.get('BATCH_LENGTH')!=1:raise ValueError('Missing batch IDs in multi-model tile')
                    bid=np.zeros((len(pos),1),dtype='int32')
                bid=bid.ravel();tri=indices.reshape(-1,3)
                if np.any(bid[tri]!=bid[tri[:,0]][:,None]):raise ValueError('Triangle crosses batch IDs')
                xyz=pos@matrix[:3,:3].T+matrix[:3,3]+np.array(rtc)
                enu=(xyz-origin_xyz)@axes.T
                for b in np.unique(bid[tri[:,0]]):
                    if int(b)!=b or not 0<=b<feature['BATCH_LENGTH']:raise ValueError('Invalid batch ID')
                    triangles=tri[bid[tri[:,0]]==b];used=np.unique(triangles);pts=enu[used]
                    part=parts.setdefault(int(b),dict(points=[],polygons=[],triangles=0,meshes=[]))
                    part['points'].append(pts);part['triangles']+=len(triangles)
                    if include_mesh:
                        tex=attrs.get('TEXCOORD_0')
                        part['meshes'].append(dict(vertices=pts.tolist(),faces=np.searchsorted(used,triangles).tolist(),
                            uv=tex[used].astype('float64').tolist() if tex is not None else None,
                            material=p.get('material',0)))
                    xyztri=enu[triangles];normal=np.cross(xyztri[:,1]-xyztri[:,0],xyztri[:,2]-xyztri[:,0]);length=np.linalg.norm(normal,axis=1)
                    keep=np.abs(normal[:,2])>length*.1
                    for t in xyztri[keep]:
                        poly=Polygon(t[:,:2])
                        if poly.area>1e-8:part['polygons'].append(poly)
        for child in node.get('children',[]):visit(child,matrix)
        active.remove(i)
    for i in roots:visit(i,axis)
    records=[]
    for bid,part in sorted(parts.items()):
        pts=np.vstack(part['points']);footprint=unary_union(part['polygons'])
        if footprint.is_empty:raise ValueError('Model has no horizontal projected surface')
        attrs={k:v[bid] for k,v in batch.items() if isinstance(v,list) and len(v)==feature['BATCH_LENGTH']}
        records.append(dict(batch_id=bid,attributes=attrs,bounds_enu_m=[pts.min(axis=0).tolist(),pts.max(axis=0).tolist()],
                            footprint=mapping(footprint),footprint_area_m2=footprint.area,triangles=part['triangles']))
        if include_mesh:records[-1]['meshes']=part['meshes']
    result=dict(origin_wgs84=list(origin),tile_centre_wgs84=list(centre),models=records,
                declared_batch_length=feature.get('BATCH_LENGTH'),extracted_models=len(records),
                geometry_source='original compressed tile geometry',images_decoded_or_retained=False)
    if include_mesh:
        result['gltf']={k:doc.get(k,[]) for k in ['materials','textures','images','bufferViews','samplers']}
    return result
