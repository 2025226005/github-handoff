"""Build binary street-object examples in a copy of the saved Elcity scene."""

import json
import math
from pathlib import Path
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

def clone_for_after(root, shared, before, after):
    originals = (root, *root.children_recursive)
    copies = {obj: obj.copy() for obj in originals}
    for obj, variant in copies.items():
        variant.name = obj.name + '_DAMAGED'
        variant.parent = copies.get(obj.parent)
        variant['damage_state'] = 1
        after.objects.link(variant)
        before.objects.link(obj)
        shared.objects.unlink(obj)
    return copies[root]


def bend_section(pole, pivot, normal, rotation):
    pole.data = pole.data.copy()
    geometry = bmesh.new()
    try:
        geometry.from_mesh(pole.data)
        bmesh.ops.bisect_plane(
            geometry, geom=[*geometry.verts, *geometry.edges, *geometry.faces],
            dist=1e-6, plane_co=pivot, plane_no=normal,
        )
        for vertex in geometry.verts:
            displacement = vertex.co - pivot
            if displacement.dot(normal) > 1e-6:
                vertex.co = pivot + rotation @ displacement
        geometry.to_mesh(pole.data)
    finally:
        geometry.free()
    pole.data.update()


def bend_pole(pole, hinge, degrees, axis='Y'):
    bend_section(pole, Vector((0, 0, hinge)), Vector((0, 0, 1)),
                 Matrix.Rotation(math.radians(degrees), 3, axis))


def darken_signal(signal):
    material = signal.data.materials[2].copy()
    material.name = 'SIGNAL_DARK_LENS'
    shader = material.node_tree.nodes['Principled BSDF']
    shader.inputs['Emission Strength'].default_value = 0
    shader.inputs['Base Color'].default_value = (.075, .012, .008, 1)
    signal.data.materials[2] = material


def drop_signal_arm(signal, heading):
    along = Vector((math.cos(heading), math.sin(heading), 0))
    axis = Vector((-along.y, along.x, 0))
    pivot = along * .70 + Vector((0, 0, 5.40))
    bend_section(signal, pivot, along, Matrix.Rotation(math.radians(61), 3, axis))
    darken_signal(signal)


def ground_ray(scene):
    vertices, triangles = [], []
    for obj in scene.objects:
        if obj.get('role') != 'terrain' and obj.name not in {'ROAD', 'AREA_ROAD', 'SIDEWALK', 'AREA_SIDEWALK'}:
            continue
        start = len(vertices)
        obj.data.calc_loop_triangles()
        vertices.extend(obj.matrix_world @ v.co for v in obj.data.vertices)
        triangles.extend(tuple(start + i for i in face.vertices) for face in obj.data.loop_triangles)
    bvh = BVHTree.FromPolygons(vertices, triangles, all_triangles=True)
    top = max(v.z for v in vertices) + 10

    def height(x, y):
        hit, _, _, _ = bvh.ray_cast(Vector((x, y, top)), Vector((0, 0, -1)))
        if hit is None:
            raise ValueError(f'No support surface at {x:.3f}, {y:.3f}')
        return hit.z

    return height


def seat_on_ground(root, height):
    bpy.context.view_layer.update()
    lowest_gap = min(
        p.z - height(p.x, p.y)
        for obj in (root, *root.children_recursive)
        for vertex in obj.data.vertices
        for p in (obj.matrix_world @ vertex.co,)
    )
    root.location.z += .014 - lowest_gap


def tip_vehicle(car, height):
    car.rotation_quaternion = car.rotation_quaternion @ Matrix.Rotation(math.pi / 2, 3, 'X').to_quaternion()
    seat_on_ground(car, height)


def split_streetlight(pole, collection, height):
    section = pole.copy()
    section.name = pole.name + '_FALLEN_SECTION'
    for obj, keep_upper in ((pole, False), (section, True)):
        obj.data = obj.data.copy()
        mesh = bmesh.new()
        try:
            mesh.from_mesh(obj.data)
            bmesh.ops.bisect_plane(mesh, geom=[*mesh.verts, *mesh.edges, *mesh.faces],
                                  plane_co=(0, 0, .37), plane_no=(0, 0, 1),
                                  clear_inner=keep_upper, clear_outer=not keep_upper, dist=1e-6)
            mesh.to_mesh(obj.data)
        finally:
            mesh.free()
        obj.data.update()
    collection.objects.link(section)
    section.parent = pole
    bpy.context.view_layer.update()
    start = pole.matrix_world @ Vector((.60, -.08, 0))
    length = max(vertex.co.z for vertex in section.data.vertices) - .37
    end = pole.matrix_world @ Vector((.60 + length, -.08, 0))
    slope = math.atan2(height(end.x, end.y) - height(start.x, start.y), length)
    section.matrix_basis = (
        Matrix.Translation((.60, -.08, 0))
        @ Matrix.Rotation(math.pi / 2 - slope, 4, 'Y')
        @ Matrix.Rotation(math.pi / 2, 4, 'Z')
        @ Matrix.Translation((0, 0, -.37))
    )
    seat_on_ground(section, height)


def dent_vehicle_roof(car, collection):
    from traffic_blender import MeshBuilder

    car.data = car.data.copy()
    mesh = bmesh.new()
    try:
        mesh.from_mesh(car.data)
        roof_height = max(v.co.z for v in mesh.verts)
        roof = next(f for f in mesh.faces if all(v.co.z > roof_height - .015 for v in f.verts))
        center = roof.calc_center_median()
        # Add a depressed ring and an impact point while preserving the roof perimeter.
        rim = list(roof.verts)
        ring = [mesh.verts.new(center.lerp(v.co, .54) - Vector((0, 0, .14))) for v in rim]
        impact = mesh.verts.new(center + Vector((.14, -.09, -.34)))
        mesh.faces.remove(roof)
        for i, edge in enumerate(rim):
            j = (i + 1) % len(rim)
            mesh.faces.new((edge, rim[j], ring[j], ring[i]))
            mesh.faces.new((ring[i], ring[j], impact))
        mesh.normal_update()
        mesh.to_mesh(car.data)
    finally:
        mesh.free()
    car.data.update()
    metal = bpy.data.materials.new('Debris · weathered roofing sheet')
    metal.diffuse_color = (.31, .34, .35, 1)
    panel = MeshBuilder()
    for i in range(10):
        x0 = -.66 + .132 * i
        x1 = x0 + .132
        z0 = roof_height - .09 + .040 * (i % 2) + .34 * max(0., abs(x0) - .29)
        z1 = roof_height - .09 + .040 * ((i + 1) % 2) + .34 * max(0., abs(x1) - .29)
        panel.face([(x0, -.19, z0), (x1, -.19, z1), (x1, .37 - .11*x1, z1), (x0, .37 - .11*x0, z0)], 0)
    debris = bpy.data.objects.new('IMPACT_ROOFING_DEBRIS', panel.mesh('Corrugated debris', [metal]))
    debris['role'] = 'damage_debris'
    collection.objects.link(debris)
    debris.matrix_world = car.matrix_world @ Matrix.Translation((center.x, .04, 0)) @ Matrix.Rotation(.32, 4, 'Z')


def break_rear_window(car):
    car.data = car.data.copy()
    glass = bpy.data.materials.new('Broken window · exposed glass edges')
    glass.diffuse_color = (.18, .28, .31, 1)
    car.data.materials.append(glass)
    mesh = bmesh.new()
    try:
        mesh.from_mesh(car.data)
        rear = [face for face in mesh.faces if face.material_index == 1][1]
        corners = [v.co.copy() for v in rear.verts]
        center = rear.calc_center_median()
        mesh.faces.remove(rear)
        opening = (.66,.82,.34,.75,.51,.88,.52,.71,.56,.79,.40,.72,.48,.81,.31,.67)
        outer = [point.lerp(corners[(i + 1) % 4], t)
                 for i, point in enumerate(corners) for t in (0., .25, .5, .75)]
        rim = [mesh.verts.new(point) for point in outer]
        jagged = [mesh.verts.new(center.lerp(point, fraction)) for point, fraction in zip(outer, opening)]
        for i, outer_vertex in enumerate(rim):
            j = (i + 1) % len(rim)
            quad = mesh.faces.new((outer_vertex, rim[j], jagged[j], jagged[i]))
            quad.material_index = len(car.data.materials) - 1 if i % 4 == 1 else 1
        mesh.normal_update()
        mesh.to_mesh(car.data)
    finally:
        mesh.free()
    car.data.update()


def comparison_camera(name, collection, location, offset, target, width):
    data = bpy.data.cameras.new(name)
    data.type = 'ORTHO'
    data.ortho_scale = width
    data.clip_end = 90
    camera = bpy.data.objects.new(name, data)
    camera.location = location + Vector(offset)
    camera.rotation_euler = (location + Vector(target) - camera.location).to_track_quat('-Z', 'Y').to_euler()
    collection.objects.link(camera)
    return camera


def render_image(scene, camera, path):
    bpy.context.window.scene = scene
    original_camera = scene.camera
    original_path = scene.render.filepath
    scene.camera = camera
    scene.render.filepath = str(path)
    try:
        bpy.ops.render.render(write_still=True)
    finally:
        scene.camera = original_camera
        scene.render.filepath = original_path


def render_binary(scene, camera, targets, path):
    material = bpy.data.materials.new('STREET_DAMAGE_BINARY')
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    index = tree.nodes.new('ShaderNodeObjectInfo')
    emission = tree.nodes.new('ShaderNodeEmission')
    tree.links.new(index.outputs['Object Index'], emission.inputs['Color'])
    tree.links.new(emission.outputs[0], tree.nodes.new('ShaderNodeOutputMaterial').inputs['Surface'])
    parts = [part for target in targets for part in (target, *target.children_recursive)]
    saved_indexes = [obj.pass_index for obj in parts]
    layer = scene.view_layers[0]
    saved_render = scene.cycles.samples, scene.cycles.use_denoising
    original_world = scene.world
    black_world = bpy.data.worlds.new('STREET_DAMAGE_MASK_WORLD')
    black_world.use_nodes = True
    black_world.node_tree.nodes['Background'].inputs['Strength'].default_value = 0
    saved_color = scene.view_settings.view_transform, scene.view_settings.look
    layer.material_override = material
    scene.world = black_world
    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.look = 'None'
    scene.cycles.samples = 2
    scene.cycles.use_denoising = False
    for obj in parts:
        obj.pass_index = 1
    try:
        render_image(scene, camera, path)
    finally:
        for obj, pass_index in zip(parts, saved_indexes):
            obj.pass_index = pass_index
        scene.world = original_world
        layer.material_override = None
        scene.cycles.samples, scene.cycles.use_denoising = saved_render
        scene.view_settings.view_transform, scene.view_settings.look = saved_color
        bpy.data.worlds.remove(black_world)
        bpy.data.materials.remove(material)


def damage_collections(before, after):
    shared = bpy.data.collections['STREET_PILOT_TRAFFIC']
    before_col = bpy.data.collections.new('STREET_DAMAGE_BEFORE')
    before.collection.children.link(before_col)
    after_col = bpy.data.collections.new('STREET_DAMAGE_AFTER')
    after.collection.children.link(after_col)
    for obj in shared.objects:
        if obj.get('role') in {'traffic_signal', 'streetlight', 'vehicle', 'vehicle_wheel'}:
            obj['damage_state'] = 0
    bpy.context.window.scene = after
    return shared, before_col, after_col


def apply_street_variant(obj, mode, collection, height, heading=None):
    if mode == 'bent_pole_and_dark_signal':
        bend_pole(obj, 1.55, -38, 'X')
        darken_signal(obj)
    elif mode == 'drooping_signal_arm':
        drop_signal_arm(obj, heading)
    elif mode == 'leaning_streetlight':
        bend_pole(obj, .26, 70)
    elif mode == 'fallen_streetlight':
        split_streetlight(obj, collection, height)
    elif mode == 'vehicle_rolled_onto_side':
        tip_vehicle(obj, height)
    elif mode == 'roof_dent_from_windborne_panel':
        bpy.context.view_layer.update()
        dent_vehicle_roof(obj, collection)
    elif mode == 'shattered_rear_window':
        break_rear_window(obj)
    else:
        raise ValueError(f'Unknown street damage appearance: {mode}')


def build_dataset_damage(before, after, plan):
    shared, before_col, after_col = damage_collections(before, after)
    height = ground_ray(after)
    selected = {row['source_object']: row for row in plan['road_damage']}
    targets, objects = [], []
    for key, role in [('vehicles', 'vehicle'), ('signals', 'traffic_signal'), ('lamps', 'streetlight')]:
        for asset in plan['traffic'][key]:
            ident = asset['id']
            row = dict(role=role, source_object=ident, xy_m=asset['xy_m'], before=0, after=0)
            if ident in selected:
                damage = selected[ident]
                intact = shared.objects[ident]
                variant = clone_for_after(intact, shared, before_col, after_col)
                apply_street_variant(variant, damage['appearance'], after_col, height, damage.get('arm_heading_rad'))
                row.update(after=1, after_object=variant.name, appearance=damage['appearance'])
                targets.append(variant)
            objects.append(row)
    if len(targets) != len(selected):
        raise ValueError('A requested street object is missing from the scene')
    return targets, objects


def build_examples(before, after):
    shared, before_col, after_col = damage_collections(before, after)
    cameras = bpy.data.collections.new('STREET_DAMAGE_DETAIL_CAMERAS')
    before.collection.children.link(cameras)
    after.collection.children.link(cameras)

    car_impact_source = 'https://www.pressian.com/pages/articles/273070'
    # Each example is framed by the same camera for the before, after, and mask images.
    examples = (
        ('traffic_signal', 'traffic_signal', 'SIGNAL_02', '지주 휨 및 소등', 'bent_pole_and_dark_signal',
         (13,1,5.7), (1,-.9,3), 9.5, 'https://www.yna.co.kr/amp/view/AKR20230124054300052'),
        ('traffic_signal_arm', 'traffic_signal', 'SIGNAL_03', '암대 꺾임 · 등기구 매달림', 'drooping_signal_arm',
         (-6.5,11.3,5.7), (2,.6,3), 9.5, 'https://mobile.newsis.com/view/NISI20190922_0000399248'),
        ('streetlight', 'streetlight', 'LAMP_SURVEY_314', '지주 기울어짐', 'leaning_streetlight',
         (6,-15,5), (2,1,3.5), 11, 'https://www.yna.co.kr/amp/view/AKR20190922011552051'),
        ('streetlight_fallen', 'streetlight', 'LAMP_SURVEY_240', '기초부 파단 · 도로 전도', 'fallen_streetlight',
         (5,-13,9.2), (2.3,2.1,3), 12.5, 'https://www.newsis.com/view/NISI20190922_0000399191'),
        ('vehicle', 'vehicle', 'CAR_05', '측면 전복', 'vehicle_rolled_onto_side',
         (5,-8,4.8), (0,0,.8), 7.5, 'https://hanzhong.ii.re.kr/storage/report/BB0000045510.pdf'),
        ('vehicle_roof', 'vehicle', 'PARKED_01', '날아온 판재 충돌 · 지붕 함몰', 'roof_dent_from_windborne_panel',
         (-4,-6,9.6), (0,0,.8), 7.0, car_impact_source),
        ('vehicle_glass', 'vehicle', 'PARKED_09', '날아온 판재 충돌 · 뒷유리 파손', 'shattered_rear_window',
         (-2,4,7), (0,0,.85), 6.6, car_impact_source),
    )
    height = ground_ray(after)
    records = []
    for case, kind, ident, label, mode, offset, center, width, source in examples:
        intact = shared.objects[ident]
        assert intact['role'] == kind
        variant = clone_for_after(intact, shared, before_col, after_col)
        apply_street_variant(variant, mode, after_col, height, .3977882)
        camera = comparison_camera('CAM_STREET_DAMAGE_' + case.upper(), cameras, intact.location, offset, center, width)
        records.append(dict(case=case, role=kind, label=label, intact=intact, damaged=variant,
                            camera=camera, appearance=mode, reference=source))
    return records


def render_examples(before, after, records, out):
    out.mkdir(parents=True, exist_ok=True)
    settings = [(scene, scene.render.resolution_x, scene.render.resolution_y,
                 scene.cycles.samples, scene.cycles.use_denoising) for scene in (before, after)]
    rows = []
    try:
        for scene, *_ in settings:
            scene.render.resolution_x = scene.render.resolution_y = 1024
            scene.cycles.samples = 8
            scene.cycles.use_denoising = True
        for record in records:
            case, intact, variant, camera = (record[key] for key in ('case', 'intact', 'damaged', 'camera'))
            assert intact.name in before.objects and intact.name not in after.objects and intact['damage_state'] == 0
            assert variant.name in after.objects and variant.name not in before.objects and variant['damage_state'] == 1
            render_image(before, camera, out / f'{case}_before.png')
            render_image(after, camera, out / f'{case}_after.png')
            render_binary(after, camera, (variant,), out / f'{case}_mask_raw.png')
            rows.append(dict(case=case, role=record['role'], label=record['label'], appearance=record['appearance'],
                             source_object=intact.name, after_object=variant.name, camera=camera.name, before=0, after=1,
                             reference=record['reference']))
    finally:
        for scene, width, height, samples, denoising in settings:
            scene.render.resolution_x, scene.render.resolution_y = width, height
            scene.cycles.samples, scene.cycles.use_denoising = samples, denoising

    report = {
        'labels': {'0': 'undamaged', '1': 'damaged'},
        'mask_png_values': {'0': 'background or undamaged', '255': 'visible whole damaged object'},
        'examples': rows,
    }
    (out / 'street_damage_states.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')


def main(out):
    before = bpy.data.scenes['01_BEFORE']
    after = bpy.data.scenes['02_AFTER']
    render_examples(before, after, build_examples(before, after), out)
    bpy.context.window.scene = after
    bpy.ops.wm.save_as_mainfile(filepath=str(out / 'model.blend'), compress=True)


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main(Path(sys.argv[sys.argv.index('--') + 1]))
