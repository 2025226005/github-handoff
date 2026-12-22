"""Build/modify/render a prepared region in a separate Blender batch process."""
import argparse,hashlib,json,math,random,sys,time
from pathlib import Path
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parent/'typhoon_building'))
from blender_geometry import meshob,signature,image_material,flat_material,borrowed_materials,surface_uv,roof_material,aerial_roof_uv
from combined_masks import RAW as COMBINED_MASK_RAW,is_debris,render_objects
from damage import apply as damage_object
from damage_detail import DebrisGround
from damage_profiles import RESCUENET_PROFILE
from flight_camera import HORIZONTAL_FOV_DEG, ground_width

parser=argparse.ArgumentParser();parser.add_argument('--plan',type=Path,required=True)
args=parser.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
plan=json.loads(args.plan.read_text(encoding='utf-8'));prepared=plan['prepared'];options=plan['options'];OUT=Path(plan['output'])
bpy.ops.wm.read_factory_settings(use_empty=True);bpy.context.preferences.filepaths.save_version=0
before=bpy.context.scene;before.name='01_BEFORE';col=bpy.data.collections.new('BUILDINGS_ORIGINAL_AND_COMPLETED');before.collection.children.link(col)
materials={};objects={};original_checks=[]

def native_material(record,index):
    native=record['native'];mats=native['materials'];mat=mats[index] if index<len(mats) else {}
    pbr=mat.get('pbrMetallicRoughness',{});tex=pbr.get('baseColorTexture');image=None
    if tex and tex.get('texCoord',0)==0:
        source=native['gltf_textures'][tex['index']];i=source.get('extensions',{}).get('KHR_texture_basisu',{}).get('source',source.get('source'))
        image=native['local_images'].get(str(i))
    key=(native['source_url'],index)
    if key not in materials:
        factor=pbr.get('baseColorFactor',[1,1,1,1]);unlit='KHR_materials_unlit' in mat.get('extensions',{})
        materials[key]=image_material('VW_SOURCE_'+str(len(materials)),image,factor,unlit) if image else flat_material('VW_UNTEXTURED_'+str(len(materials)),factor[:3])
    return materials[key],image,tex

for record in prepared['buildings']:
    if record.get('above_ground_model_excluded'):continue
    ident=record['building_id'];appearance=record.get('borrowed_appearance');borrowed=borrowed_materials(appearance);parts=[];mats=[];textured_uv_errors=[]
    roof=record.get('roof_appearance');roof_mat=roof_material(roof) if roof else None
    if record['geometry_kind']=='vworld_original':
        native=record['native']
        for mesh in native['meshes']:
            material,image,tex=native_material(record,mesh['material']);verts=[Vector(v) for v in mesh['vertices']]
            good=image is not None and mesh['uv'] is not None
            for face in mesh['faces']:
                vs=[verts[i] for i in face];normal=(vs[1]-vs[0]).cross(vs[2]-vs[0]).normalized()
                if good:
                    coords=[list(mesh['uv'][i]) for i in face];tr=(tex or {}).get('extensions',{}).get('KHR_texture_transform',{})
                    s=tr.get('scale',[1,1]);off=tr.get('offset',[0,0]);theta=tr.get('rotation',0);c,si=math.cos(theta),math.sin(theta)
                    coords=[(off[0]+c*s[0]*u-si*s[1]*v,off[1]+si*s[0]*u+c*s[1]*v) for u,v in coords]
                    # Match Blender's official glTF importer (mesh.py): UV V
                    # is flipped from glTF's top-left to Blender's bottom-left.
                    coords=[(u,1-v) for u,v in coords]
                    chosen=material
                else:
                    chosen=borrowed[0 if normal.z>.6 else 1] if appearance else material
                    coords=surface_uv(vs,normal,appearance,record['ground_z_m'])
                    if roof and normal.z>.6:chosen=roof_mat;coords=aerial_roof_uv(vs,roof)
                if chosen not in mats:mats.append(chosen)
                parts.append(dict(v=vs,uv=coords,mat=mats.index(chosen),source_textured=good))
    else:
        mats=borrowed
        if roof:mats[0]=roof_mat
        for surface in record['fallback_surfaces']:
            vs=[Vector(v) for v in surface['vertices']];normal=(vs[1]-vs[0]).cross(vs[2]-vs[0]).normalized()
            coords=aerial_roof_uv(vs,roof) if roof and surface['kind']=='roof' else surface_uv(vs,normal,appearance,record['ground_z_m'])
            parts.append(dict(v=vs,uv=coords,mat=0 if surface['kind']=='roof' else 1,source_textured=False))
    ob=meshob('BUILDING_'+ident,parts,mats,col,building_id=ident);ob['geometry_kind']=record['geometry_kind'];ob['texture_kind']=record['texture_kind'];ob['register_pk']=record.get('register_pk') or ''
    dimensions=record.get('building_dimensions')
    if dimensions:
        ob['building_height_m']=dimensions['height_m']
        ob['height_basis']=dimensions['height_source']
        ob['register_height_status']=dimensions['register_height_status']
        if dimensions['registered_height_m'] is not None:ob['registered_height_m']=dimensions['registered_height_m']
    if 'native' in record:ob['source_model_key']=record['native']['source_model_key']
    if roof:ob['roof_texture_source']=roof['source'];ob['roof_photo_quality']=roof['quality']
    objects[ident]=ob
    # meshob duplicates vertices at face boundaries, but source world positions
    # and textured UV corners must survive the Blender float conversion.
    error=0.;uv_error=0.;corner=0
    for polygon,p in zip(ob.data.polygons,parts):
        for li,v in zip(polygon.loop_indices,p['v']):
            error=max(error,(ob.data.vertices[ob.data.loops[li].vertex_index].co-v).length)
        if p['source_textured']:
            for li,uv in zip(polygon.loop_indices,p['uv']):
                uv_error=max(uv_error,(ob.data.uv_layers.active.data[li].uv-Vector(uv)).length)
    original_checks.append(dict(building_id=ident,position_error_m=error,textured_uv_error=uv_error))
    if appearance:
        ob['texture_donor_model']=appearance['donor']['model_key'];ob['donor_identity_status']=appearance['source_identity_status']

ground_data=prepared['background']['terrain'];ground_parts=[]
for face in ground_data['faces']:ground_parts.append(dict(v=[Vector(ground_data['vertices'][i]) for i in face],uv=[ground_data['uv'][i] for i in face]))
site=bpy.data.collections.new('DISPLAY_TERRAIN');before.collection.children.link(site)
ground=meshob('TERRAIN_APPROXIMATE_DSM_CLEANED',ground_parts,[image_material('AERIAL_GROUND_CLEANED',prepared['background']['image'])],site,role='terrain')
ground_bvh=BVHTree.FromPolygons([Vector(v) for v in ground_data['vertices']],ground_data['faces'],all_triangles=False)
ground_top=max(v[2] for v in ground_data['vertices'])+100
def ground_at(x,y):
    hit=ground_bvh.ray_cast(Vector((x,y,ground_top)),Vector((0,0,-1)))[0]
    return float(hit.z) if hit is not None else None
before.world=bpy.data.worlds.new('WORLD');before.world.use_nodes=True;before.world.node_tree.nodes['Background'].inputs[0].default_value=(.46,.55,.65,1);before.world.node_tree.nodes['Background'].inputs[1].default_value=.7
sun_data=bpy.data.lights.new('SUN','SUN');sun_data.energy=2.5;sun_data.angle=.1;sun=bpy.data.objects.new('SUN',sun_data);before.collection.objects.link(sun);sun.rotation_euler=(.45,-.35,-.5)
extent=prepared['extent_m'];top=max((v.co.z for o in objects.values() for v in o.data.vertices),default=10)
def camera(name,position,target,scale):
    cd=bpy.data.cameras.new(name);ob=bpy.data.objects.new(name,cd);before.collection.objects.link(ob);ob.location=position;ob.rotation_euler=(Vector(target)-ob.location).to_track_quat('-Z','Y').to_euler();cd.type='ORTHO';cd.ortho_scale=scale;cd.clip_end=10000;return ob
cameras={'ortho':camera('CAM_NORTH_UP',(0,0,max(500,top+extent*3)),(0,0,0),extent),
         'oblique':camera('CAM_OBLIQUE',(extent*.9,-extent*1.2,max(extent*.95,top*.8+extent*.4)),(0,0,min(top*.25,extent*.2)),max(extent*1.25,top*1.2))}
flight_height=options.get('flight_height_m')
if flight_height is not None:
    center_ground=ground_at(0.0,0.0)
    if center_ground is None:
        raise ValueError('Terrain is unavailable under the flight camera.')
    flight_camera=cameras['ortho']
    flight_camera.location.z=center_ground+flight_height
    flight_camera.data.type='PERSP'
    flight_camera.data.sensor_fit='HORIZONTAL'
    flight_camera.data.angle=math.radians(HORIZONTAL_FOV_DEG)
if options.get('dataset_mode'):cameras={'ortho':cameras['ortho']}
before.camera=cameras.get('oblique',cameras['ortho'])
source_hashes={i:signature(o.data) for i,o in objects.items()}
after=bpy.data.scenes.new('02_AFTER');after.world=before.world;after.collection.children.link(site)
after_col=bpy.data.collections.new('AFTER_BUILDINGS_AND_DAMAGE');after.collection.children.link(after_col)
for o in [sun,*cameras.values()]:after.collection.objects.link(o)
after_objects={}
for ident,ob in objects.items():
    clone=ob.copy();clone.data=ob.data.copy();after_col.objects.link(clone);after_objects[ident]=clone
references=bpy.data.collections.new('ANNOTATION_ONLY_REMOVED_SURFACES');damage=[]
records={r['building_id']:r for r in prepared['buildings']}
explicit=options.get('damage_plan')
debris_ground=None
if any(entry['profile'].get('criteria') == RESCUENET_PROFILE for entry in (explicit or {}).values()):
    def bounds(ob):
        xs, ys, _ = zip(*ob.bound_box)
        return min(xs), min(ys), max(xs), max(ys)
    debris_ground=DebrisGround((bounds(ob) for ob in objects.values()),extent)
for ident,ob in after_objects.items():
    seed=int(hashlib.sha256((ident+str(options['seed'])).encode()).hexdigest()[:12],16)
    if explicit is not None:
        selected=explicit.get(ident)
        if selected is None:continue
        grade=selected['grade'];profile=selected['profile']
    else:
        if options['damage_grade']=='none' or random.Random(seed).random()>=options['damage_fraction']:continue
        grade=options['damage_grade'];profile=None
    damage.append(damage_object(ob,records[ident],grade,after_col,references,seed,profile=profile,ground_at=ground_at,
                                debris_ground=debris_ground))
assert all(signature(ob.data)==source_hashes[ident] for ident,ob in objects.items())
applied=[r for r in damage if r['applied']]
if applied and (not options.get('dataset_mode') or options.get('review_views')):
    def distance_to_center(r):
        bounds=objects[r['building_id']].bound_box
        return (sum(v[0] for v in bounds)/8)**2+(sum(v[1] for v in bounds)/8)**2
    record=next((r for r in applied if r['building_id']==options.get('review_building_id')),min(applied,key=distance_to_center))
    ob=objects[record['building_id']];vs=[v.co for v in ob.data.vertices];center=sum(vs,Vector())/len(vs);width=max(max(v[k] for v in vs)-min(v[k] for v in vs) for k in range(3));scale=max(width*2.5,22)
    cameras['detail']=camera('CAM_DAMAGE_DETAIL',center+Vector((scale*.8,-scale,scale*.8)),center,scale);after.collection.objects.link(cameras['detail'])
    if options.get('review_views'):
        cameras['detail_ortho']=camera('CAM_DAMAGE_DETAIL_ORTHO',(center.x,center.y,max(500,center.z+100)),center,scale*.75);after.collection.objects.link(cameras['detail_ortho'])

if options.get('only_review_views'):cameras={k:v for k,v in cameras.items() if k.startswith('detail')}
street_proof = None
street_examples = []
street_targets = []
street_records = []
if 'streets' in plan:
    sys.path.insert(0, str(HERE.parent / 'street_scene'))
    from add_streets_blender import add_layers,configure_street_overview
    streets = plan['streets']
    surfaces, _, _, _, street_ground, street_proof = add_layers(streets, before, after)
    x, y = streets['camera_eye']
    tx, ty = streets['camera_target']
    street_camera_data = bpy.data.cameras.new('CAM_STREET_EYE_1_7M')
    street_camera_data.lens = 30
    street_camera = bpy.data.objects.new(street_camera_data.name, street_camera_data)
    street_camera.location = (x, y, street_ground(x, y) + 1.7)
    aim = Vector((tx, ty, street_ground(tx, ty) + .6))
    street_camera.rotation_euler = (aim - street_camera.location).to_track_quat('-Z', 'Y').to_euler()
    surfaces.objects.link(street_camera)
    if streets.get('damage_examples'):
        from street_damage_examples_blender import build_examples, render_binary, render_examples
        street_examples = build_examples(before, after)
        street_targets = [row['damaged'] for row in street_examples]
    elif streets.get('road_damage'):
        from street_damage_examples_blender import build_dataset_damage, render_binary
        street_targets, street_records = build_dataset_damage(before, after, streets)

mask_meshes = {}
def masked_copy(original, material):
    clone = original.copy()
    key = (original.data.name, material.name)
    mesh = mask_meshes.get(key)
    if mesh is None:
        mesh = original.data.copy()
        mesh.materials.clear()
        mesh.materials.append(material)
        for polygon in mesh.polygons:
            polygon.material_index = 0
        mask_meshes[key] = mesh
    clone.data = mesh
    if original.parent is not None:
        clone.parent = None
        clone.matrix_world = original.matrix_world.copy()
    return clone

palette={0:(0,0,0),1:(1,1,0),2:(1,0,1),3:(1,0,0),4:(0,0,1),5:(1,.25,0),6:(0,1,1),7:(0,1,0)};maskmats={}
for code,color in palette.items():
    mat=bpy.data.materials.new('MASK_DS'+str(code));mat.use_nodes=True;nodes=mat.node_tree.nodes;nodes.clear();em=nodes.new('ShaderNodeEmission');em.inputs[0].default_value=(*color,1);out=nodes.new('ShaderNodeOutputMaterial');mat.node_tree.links.new(em.outputs[0],out.inputs[0]);maskmats[code]=mat
mask=bpy.data.scenes.new('03_DAMAGE_MASK');mask.world=bpy.data.worlds.new('MASK_BLACK');mask.world.use_nodes=True;mask.world.node_tree.nodes['Background'].inputs[0].default_value=(0,0,0,1)
maskcol=bpy.data.collections.new('MASK_GEOMETRY');mask.collection.children.link(maskcol)
for ob in [o for o in after.objects if o.type=='MESH']+list(references.objects):
    code=0 if options.get('combined_masks') and is_debris(ob) else int(ob.get('damage_class',0))
    clone=masked_copy(ob,maskmats[code]);clone.name='MASK_'+ob.name
    for modifier in clone.modifiers:
        if modifier.type=='SOLIDIFY':modifier.material_offset=0;modifier.material_offset_rim=0
    maskcol.objects.link(clone)
for cam in cameras.values():mask.collection.objects.link(cam)
render_scenes=[(before,'before'),(after,'after'),(mask,'mask_raw')];whole_building_mask=None
if options.get('whole_building_masks'):
    from severity_masks import GRADE_IDS,LEGACY_PALETTE,SEMANTICS
    GRADE_PALETTE=options.get('building_grade_palette',LEGACY_PALETTE)
    grade_scene=bpy.data.scenes.new('04_WHOLE_BUILDING_GRADE');grade_scene.world=mask.world
    grade_col=bpy.data.collections.new('PRE_DAMAGE_BUILDING_GRADE');grade_scene.collection.children.link(grade_col)
    grade_mats={}
    def grade_linear(channel):
        value=channel/255
        return value/12.92 if value<=.04045 else ((value+.055)/1.055)**2.4
    for code,color in enumerate(GRADE_PALETTE):
        material=bpy.data.materials.new('GRADE_'+str(code));material.use_nodes=True;nodes=material.node_tree.nodes;nodes.clear()
        emission=nodes.new('ShaderNodeEmission');emission.inputs[0].default_value=(*(grade_linear(c) for c in color),1)
        material.node_tree.links.new(emission.outputs[0],nodes.new('ShaderNodeOutputMaterial').inputs[0]);grade_mats[code]=material
    grade_by_id={d['building_id']:GRADE_IDS[d['grade']] for d in applied};labelled=0;preserved=True
    # Original whole meshes keep missing roofs/collapse regions in the label.
    # Healthy buildings are white; terrain stays black at its original depth.
    for original in [o for o in before.objects if o.type=='MESH']:
        ident=original.get('building_id')
        code=grade_by_id.get(ident,options.get('undamaged_building_id',0)) if ident else 0
        clone=masked_copy(original,grade_mats[code]);clone.name='WHOLE_GRADE_'+original.name
        grade_col.objects.link(clone)
        if original.get('building_id'):
            labelled+=int(ident in grade_by_id);preserved=preserved and signature(clone.data)==source_hashes[original['building_id']]
    for cam in cameras.values():grade_scene.collection.objects.link(cam)
    whole_building_mask=dict(building_count=len(objects),labelled_buildings=labelled,source_meshes_equal_before=preserved,grade_by_building=grade_by_id,palette=GRADE_PALETTE,
        undamaged_building_id=options.get('undamaged_building_id',0),semantics=SEMANTICS)
    render_scenes.append((grade_scene,'building_mask_raw'))
for scene,prefix in render_scenes:
    is_mask=prefix in ['mask_raw','building_mask_raw']
    scene.render.engine='CYCLES';scene.cycles.samples=1 if is_mask else options['samples'];scene.cycles.use_denoising=not is_mask;scene.cycles.max_bounces=4
    scene.cycles.seed=int(options['seed'])%(2**31-1)
    scene.render.image_settings.file_format='PNG';scene.render.resolution_percentage=100;scene.view_settings.view_transform='Standard' if is_mask else 'AgX'
    if is_mask:scene.view_settings.look='None'
views={}
for view,cam in cameras.items():
    size=options['render_size'] if not view.startswith('detail') else 1200
    views[view]=dict(resolution=[size,size],camera_location=list(cam.location),camera_rotation_euler=list(cam.rotation_euler),ortho_scale=cam.data.ortho_scale,
                    shared_camera_before_after=True,cycles_seed=int(options['seed'])%(2**31-1))
    if cam.data.type=='PERSP':
        from bpy_extras.object_utils import world_to_camera_view
        views[view].pop('ortho_scale')
        views[view].update(projection='perspective',flight_height_agl_m=flight_height,
                           center_ground_z_m=center_ground,horizontal_fov_deg=HORIZONTAL_FOV_DEG,
                           nominal_ground_width_m=ground_width(flight_height))
        bpy.context.window.scene=before
        before.render.resolution_x=before.render.resolution_y=size
        bpy.context.view_layer.update()
        for damage_case in applied:
            original=objects[damage_case['building_id']]
            damage_case['roof_projection_uv']=[
                [list(world_to_camera_view(before,cam,original.matrix_world@original.data.vertices[i].co)[:2])
                 for i in polygon.vertices]
                for polygon in original.data.polygons if polygon.normal.z>.6
            ]
    for scene,prefix in render_scenes:
        bpy.context.window.scene=scene;scene.camera=cam;scene.render.resolution_x=size;scene.render.resolution_y=size;scene.render.filepath=str(OUT/(prefix+'_'+view+'.png'))
        hidden=[]
        if view.startswith('detail') and options.get('review_views'):
            hero=record['building_id']
            for item in scene.objects:
                if item.type=='MESH' and item.get('building_id') and item['building_id']!=hero:
                    hidden.append((item,item.hide_render));item.hide_render=True
        try:
            if not options.get('no_render'):
                if scene==after and not applied and not street_targets:
                    import shutil
                    shutil.copyfile(OUT/f'before_{view}.png',OUT/f'after_{view}.png')
                else:bpy.ops.render.render(write_still=True)
        finally:
            for item,value in hidden:item.hide_render=value
    print('REGION_RENDERED',view,flush=True)
    if options.get('combined_masks') and view == 'ortho' and not options.get('no_render'):
        render_objects(after, cam, OUT / COMBINED_MASK_RAW)
    if street_targets and view == 'ortho' and not options.get('no_render'):
        render_binary(after, cam, street_targets, OUT / 'street_damage_mask_raw_ortho.png')
if street_examples and not options.get('no_render'):
    render_examples(before, after, street_examples, OUT / 'street_damage')
for scene,name in [(before,'model_before.glb'),(after,'model_after.glb')]:
    if options.get('dataset_mode'):continue
    bpy.context.window.scene=scene;bpy.ops.object.select_all(action='DESELECT')
    for ob in scene.objects:
        if ob.type=='MESH':ob.select_set(True)
    bpy.ops.export_scene.gltf(filepath=str(OUT/name),export_format='GLB',use_selection=True,export_cameras=False,export_lights=False)
for image in bpy.data.images:
    if image.source=='FILE' and not image.packed_file:image.pack()
summary=dict(buildings=len(objects),original_source_geometry_unchanged=True,native_position_and_uv_checks=original_checks,
             source_mesh_hashes=source_hashes,damage=damage,applied_damage_buildings=len(applied),views=views,
             assumptions=['flat roof for missing source models','borrowed facades and aerial roof projections are appearance approximations','aerial semantic alignment and capture date not automatically verified','DSM ground and alignment are graphical approximations','static low-rise damage preset; no wind solver'],
             renderer='Blender Cycles',source_snapshot=prepared['source_snapshot'],dataset_mode=options.get('dataset_mode',False),
             damage_plan=options.get('damage_plan'))
if whole_building_mask is not None:summary['whole_building_mask']=whole_building_mask
if street_proof is not None:summary['streets']=street_proof
if street_examples and not options.get('no_render'):
    summary['street_damage'] = dict(count=len(street_examples), examples='street_damage/street_damage_states.json',
                                    orthophoto_mask='street_damage_mask_binary_ortho.png')
if street_records:
    summary['street_damage'] = dict(count=len(street_targets), objects=street_records,
                                    orthophoto_mask='street_damage_mask_binary_ortho.png')
(OUT/'scene_measurements.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
text=bpy.data.texts.new('BUILDING_SOURCE_AND_DAMAGE_RECORDS');text.write(json.dumps(summary,ensure_ascii=False,indent=2))
bpy.context.window.scene=after;after.camera=cameras.get('oblique') or cameras.get('ortho') or next(iter(cameras.values()))
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type=='VIEW_3D':area.spaces.active.shading.type='MATERIAL';area.spaces.active.region_3d.view_location=(0,0,5);area.spaces.active.region_3d.view_distance=extent*1.3
if street_proof is not None:configure_street_overview(extent)
if not options.get('dataset_mode') or options.get('save_blend'):
    if options.get('dataset_mode'):
        for saved_scene,prefix in render_scenes:
            folder='masks' if 'mask' in prefix else 'images'
            saved_scene.camera=cameras['ortho'];saved_scene.render.filepath=f'//{folder}/{prefix}_ortho.png'
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'model.blend'),compress=True)
    proof=dict(scenes=[s.name for s in bpy.data.scenes],all_file_images_packed=all(i.packed_file is not None for i in bpy.data.images if i.source=='FILE'),
               original_geometry_unchanged=all(signature(o.data)==source_hashes[i] for i,o in objects.items()),
               before_buildings=len(objects),after_buildings=len(after_objects),damaged_buildings=len(applied))
    (OUT/'blender_artifact.json').write_text(json.dumps(proof),encoding='utf-8')
print('REGION_SCENE_COMPLETE',len(objects),'buildings',len(applied),'damage cases',flush=True)
