"""Blender scene helpers shared by construction and localized damage generation."""
import hashlib,math,struct
import bpy
from mathutils import Vector

def meshob(name,parts,materials,col,code=0,role='building',building_id=None):
    if not parts:return None
    vertices=[];faces=[];uvs=[]
    for p in parts:
        start=len(vertices);vertices.extend(p['v']);faces.append(tuple(range(start,len(vertices))));uvs.extend(p.get('uv',[(0,0)]*len(p['v'])))
    me=bpy.data.meshes.new(name);me.from_pydata(vertices,[],faces);me.update();uv=me.uv_layers.new(name='UVMap')
    for value,coord in zip(uv.data,uvs):value.uv=coord
    for material in materials:me.materials.append(material)
    for polygon,p in zip(me.polygons,parts):polygon.material_index=p.get('mat',0)
    ob=bpy.data.objects.new(name,me);col.objects.link(ob);ob['damage_class']=code;ob['role']=role
    if building_id is not None:ob['building_id']=building_id
    return ob

def polygons(ob):
    me=ob.data;me.calc_loop_triangles();uv=me.uv_layers.active.data;output=[]
    for tri in me.loop_triangles:
        vs=[ob.matrix_world@me.vertices[i].co for i in tri.vertices];normal=(vs[1]-vs[0]).cross(vs[2]-vs[0]).normalized()
        output.append(dict(v=vs,uv=[uv[i].uv.copy() for i in tri.loops],mat=me.polygons[tri.polygon_index].material_index,
                           index=len(output),normal=normal,normal_z=normal.z))
    return output

def signature(me):
    h=hashlib.sha256()
    for v in me.vertices:h.update(struct.pack('<3f',*v.co))
    for p in me.polygons:h.update(struct.pack('<'+'I'*len(p.vertices),*p.vertices))
    for layer in me.uv_layers:
        for value in layer.data:h.update(struct.pack('<2f',*value.uv))
    return h.hexdigest()

def flat_material(name,color,metal=0):
    m=bpy.data.materials.new(name);m.use_nodes=True;p=m.node_tree.nodes['Principled BSDF'];p.inputs['Base Color'].default_value=(*color,1);p.inputs['Roughness'].default_value=.8;p.inputs['Metallic'].default_value=metal;return m

def image_material(name,path,factor=(1,1,1,1),unlit=False):
    m=bpy.data.materials.new(name);m.use_nodes=True;n=m.node_tree.nodes;l=m.node_tree.links;tex=n.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(path,check_existing=True);tex.extension='REPEAT'
    if unlit:
        shader=n.new('ShaderNodeEmission');shader.inputs['Strength'].default_value=1;l.new(shader.outputs[0],n['Material Output'].inputs['Surface'])
    else:shader=n['Principled BSDF'];shader.inputs['Roughness'].default_value=.83
    target=shader.inputs['Color'] if unlit else shader.inputs['Base Color']
    if tuple(factor[:3])!=(1,1,1):
        mix=n.new('ShaderNodeMixRGB');mix.blend_type='MULTIPLY';mix.inputs[0].default_value=1;mix.inputs[2].default_value=factor;l.new(tex.outputs['Color'],mix.inputs[1]);l.new(mix.outputs[0],target)
    else:l.new(tex.outputs['Color'],target)
    return m

def borrowed_materials(appearance):
    mats=[]
    for kind,color in [('roof',(.35,.39,.41)),('facade',(.62,.61,.57))]:
        surface=(appearance or {}).get(kind)
        mats.append(image_material('BORROWED_'+kind,surface['image']) if surface else flat_material('NEUTRAL_'+kind,color))
    return mats

def roof_material(appearance):
    if appearance['source']=='local_aerial_projection':
        mat=image_material('LOCAL_AERIAL_ROOF',appearance['image'])
        mat.node_tree.nodes.get('Image Texture').extension='CLIP'
        return mat
    return flat_material('ROOF_MATERIAL_ASSUMPTION_'+appearance['neutral_material_group'],appearance['neutral_color'])

def aerial_roof_uv(vertices,appearance):
    extent=appearance['extent_m']
    return [(v.x/extent+.5,v.y/extent+.5) for v in vertices]

def surface_uv(vertices,normal,appearance,z_origin=0):
    kind='roof' if normal.z>.6 else 'facade';surface=(appearance or {}).get(kind) or {}
    width=max(surface.get('width_m',4),.25);height=max(surface.get('height_m',3.1),.25)
    if kind=='roof':return [(v.x/width,v.y/height) for v in vertices]
    axis=Vector((-normal.y,normal.x,0)).normalized()
    return [(v.dot(axis)/width,(v.z-z_origin)/height) for v in vertices]
