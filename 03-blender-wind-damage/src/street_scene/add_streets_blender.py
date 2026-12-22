"""Add terrain, road, and vegetation layers to a copy of the existing Blender scene."""
import hashlib
import json
from pathlib import Path
import sys

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def building_fingerprint(scene):
    rows = []
    for obj in scene.objects:
        if obj.type != 'MESH' or obj.get('role') != 'building':
            continue
        data = obj.data
        digest = hashlib.sha256()
        for seq in (data.vertices, data.polygons, data.uv_layers.active.data):
            for item in seq:
                key = item.co if hasattr(item, 'co') else item.uv if hasattr(item, 'uv') else item.vertices
                digest.update(repr(tuple(key)).encode())
        rows.append((obj.name, obj.get('building_id'), tuple(m.name for m in data.materials), digest.hexdigest()))
    return sorted(rows)


def material(name, color, roughness, granular):
    value = bpy.data.materials.new(name)
    value.diffuse_color = (*color, 1)
    value.use_nodes = True
    nodes = value.node_tree.nodes
    links = value.node_tree.links
    base = nodes.get('Principled BSDF')
    base.inputs['Base Color'].default_value = (*color, 1)
    base.inputs['Roughness'].default_value = roughness
    if granular:
        grain = nodes.new('ShaderNodeTexNoise')
        grain.inputs['Scale'].default_value = 140
        coordinates = nodes.new('ShaderNodeTexCoord')
        links.new(coordinates.outputs['Object'], grain.inputs['Vector'])
        bump = nodes.new('ShaderNodeBump')
        bump.inputs['Strength'].default_value = .27
        bump.inputs['Distance'].default_value = .008
        links.new(grain.outputs['Fac'], bump.inputs['Height'])
        links.new(bump.outputs['Normal'], base.inputs['Normal'])
    return value


def configure_street_overview(extent=1000):
    # Keep the city-scale perspective depth buffer precise in Material Preview.
    # Other workspaces and the street-level camera retain their own clipping.
    layout = bpy.data.screens.get('Layout')
    if layout is None:
        return
    for area in layout.areas:
        if area.type == 'VIEW_3D':
            space = area.spaces.active
            space.clip_end = max(1000, 2.4 * extent)
            space.clip_start = max(.1, .004 * extent)


def add_layers(plan, before, after):
    original = {s.name: building_fingerprint(s) for s in (before, after)}
    terrain = next(obj for obj in before.objects if obj.get('role') == 'terrain')
    assert any(obj == terrain for obj in after.objects), 'Expected shared DSM terrain'
    if plan.get('aerial_ground'):
        aerial = terrain.data.materials[0] if terrain.data.materials else None
        nodes = aerial.node_tree.nodes if aerial is not None and aerial.node_tree is not None else ()
        if not any(node.type == 'TEX_IMAGE' and node.image is not None for node in nodes):
            raise ValueError('Expected an aerial image on the DSM terrain')
        terrain['surface_appearance'] = 'vworld_aerial'
    else:
        terrain.name = 'TERRAIN_DSM_PLAIN'
        terrain['surface_appearance'] = 'plain_neutral_material'
        previous_materials = [m for m in terrain.data.materials if m is not None]
        terrain.data.materials.clear()
        ground_color = plan.get('ground_color', (.27, .28, .27))
        terrain.data.materials.append(material('DSM_PLAIN_GROUND', ground_color, .95, False))
        for previous in previous_materials:
            if previous.users == 0:
                bpy.data.materials.remove(previous)
    terrain_vertices = [terrain.matrix_world @ v.co for v in terrain.data.vertices]
    terrain.data.calc_loop_triangles()
    bvh = BVHTree.FromPolygons(
        terrain_vertices, [tuple(triangle.vertices) for triangle in terrain.data.loop_triangles], all_triangles=True,
    )
    height = max(v.z for v in terrain_vertices) + 10
    surfaces = bpy.data.collections.new('STREET_PILOT_ROADS')
    planting = bpy.data.collections.new('STREET_PILOT_VEGETATION') if 'vegetation' in plan else None
    traffic = bpy.data.collections.new('STREET_PILOT_TRAFFIC') if 'traffic' in plan else None
    for scene in (before, after):
        scene.collection.children.link(surfaces)
        if planting is not None:
            scene.collection.children.link(planting)
        if traffic is not None:
            scene.collection.children.link(traffic)

    def ground(x, y):
        hit, _, _, _ = bvh.ray_cast(Vector((x, y, height)), Vector((0, 0, -1)))
        if hit is None:
            raise ValueError(f'Point outside the terrain: {x:.2f}, {y:.2f}')
        return hit.z

    specs = {
        'ROAD': (.07, (.105, .108, .110), .95),
        'SIDEWALK': (.19, (.34, .31, .27), .86),
        'LANE_MARKING': (.085, (.73, .72, .65), .90),
        'VEGETATION_GROUND': (.025, (.078, .135, .045), .98),
        'LINK_PAVEMENT': (.070, (.235, .137, .097), .95),
        'LINK_CROSSING': (.086, (.78, .77, .69), .91),
        'TRAFFIC_ISLAND': (.25, (.35, .33, .28), .93),
        'PARKING_PAVEMENT': (.066, (.16, .17, .17), .96),
        'PARKING_ACCESS': (.066, (.131, .138, .139), .96),
        'PARKING_BAYS': (.083, (.82, .81, .71), .90),
        'COLORED_PAVEMENT': (.078, (.225, .096, .061), .91),
        'CENTER_YELLOW': (.089, (.77, .48, .066), .9),
        'AREA_ROAD': (.070, (.105, .108, .110), .95),
        'AREA_SIDEWALK': (.12, (.29, .28, .26), .96),
        'AREA_PROMENADE': (.075, (.38, .35, .30), .94),
        'AREA_BEACH': (.038, (.55, .43, .27), .96),
        'AREA_COAST_WATER': (.042, (.027, .123, .157), .55),
    }
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from street_surface_blender import apply_surface_pattern, build_curb
    surface_detail = plan.get('surface_detail')
    asphalt = {'ROAD', 'PARKING_PAVEMENT', 'PARKING_ACCESS', 'COLORED_PAVEMENT'}
    pavers = {'SIDEWALK', 'LINK_PAVEMENT', 'TRAFFIC_ISLAND'}
    metrics, surface_objects = [], {}
    for layer in plan['layers']:
        name = layer['name']
        offset, color, roughness = specs[name]
        vertices = []
        faces = []
        vertex_index = {}
        for triangle in layer['triangles']:
            face = []
            for x, y in triangle:
                xy = (x, y)
                if xy not in vertex_index:
                    vertex_index[xy] = len(vertices)
                    vertices.append((x, y, ground(x, y) + offset))
                face.append(vertex_index[xy])
            faces.append(face)
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(vertices, [], faces)
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        is_planting = name == 'VEGETATION_GROUND'
        obj['source'] = plan['vegetation']['reference'] if is_planting else plan['source']
        obj['role'] = 'vegetation_ground' if is_planting else 'street_surface'
        value = material(name, color, roughness, name not in {'LANE_MARKING', 'AREA_COAST_WATER'})
        if surface_detail and name in asphalt.union(pavers):
            apply_surface_pattern(value, color, name in pavers)
        mesh.materials.append(value)
        (planting if is_planting else surfaces).objects.link(obj)
        surface_objects[name] = obj
        metrics.append(dict(name=name, area_m2=layer['area_m2'], faces=len(faces)))

    curb_faces = None
    if surface_detail:
        concrete = material('CURB_CONCRETE', (.39, .36, .31), .96, True)
        curb_faces = {
            'sidewalk': build_curb('SIDEWALK_CURB', surface_detail['curb_segments'], .052, .19, ground, concrete, surfaces),
            'island': build_curb('ISLAND_CURB', surface_detail['island_curb_segments'], .052, .25, ground, concrete, surfaces),
        }
    if planting is not None:
        from vegetation_blender import place_trees
        place_trees(plan['vegetation']['trees'], planting, ground, material)
    if traffic is not None:
        from traffic_blender import add_traffic
        contacts, poles, ground_rays = add_traffic(plan['traffic'], traffic, surface_objects, material, ground)
        review = [row for row in plan['traffic'].get('streetlight_review', []) if 'source_wgs84' in row]
        if review:
            reference = bpy.data.collections.new('STREETLIGHT_SOURCE_REVIEW')
            traffic.children.link(reference)
            reference.hide_viewport = True
            reference.hide_render = True
            for row in review:
                marker = bpy.data.objects.new(row['id'], None)
                x, y = row['source_xy_m']
                marker.location = (x, y, ground(x, y))
                marker.empty_display_type = 'SPHERE'
                marker.empty_display_size = .65
                marker['role'] = 'streetlight_source_review'
                marker['source_id'] = str(row['source_id'])
                marker['source_wgs84'] = row['source_wgs84']
                marker['source_xy_m'] = row['source_xy_m']
                marker['reason'] = row['reason']
                reference.objects.link(marker)

    assert original == {s.name: building_fingerprint(s) for s in (before, after)}
    bpy.context.window.scene = before
    bpy.context.view_layer.update()
    proof = dict(building_geometry_uv_materials_unchanged=True, buildings=len(original[before.name]),
                 source=plan['source'], road_footprint_overlap_removed_m2=plan['building_overlap_removed_m2'],
                 terrain=dict(object=terrain.name, material=terrain.data.materials[0].name,
                              appearance=terrain['surface_appearance'],
                              image_texture_nodes=sum(node.type == 'TEX_IMAGE' for node in terrain.data.materials[0].node_tree.nodes),
                              shared_between_before_and_after=True), layers=metrics)
    if planting is not None:
        trees = [obj for obj in planting.objects if obj.get('role') == 'vegetation']
        max_ground_error = max(abs(obj.location.z - ground(obj.location.x, obj.location.y)) for obj in trees)
        assert max_ground_error < .0001
        proof['vegetation'] = dict(
            trees=len(trees), shared_meshes=len({obj.data.name for obj in trees}),
            tree_base_ground_error_m=max_ground_error, shared_between_before_and_after=True, species_measured=False,
        )
    if traffic is not None:
        max_tire_gap = max(
            abs(wheel.z - c['radius'] - ground_rays[c['surface']](wheel.x,wheel.y))
            for c in contacts for wheel in [traffic.objects[c['wheel']].matrix_world.translation]
        ) if contacts else 0
        max_pole_gap = max((abs(p.location.z - ground_rays[p['support_surface']](p.location.x,p.location.y)) for p in poles), default=0)
        assert max_tire_gap < .002 and max_pole_gap < .002, 'Traffic objects should be grounded'
        counts = dict(
            vehicles=sum(obj.get('role') == 'vehicle' for obj in traffic.objects),
            signals=sum(obj.get('role') == 'traffic_signal' for obj in traffic.objects),
            lamps=sum(obj.get('role') == 'streetlight' for obj in traffic.objects),
        )
        proof['traffic'] = dict(**counts, wheels=len(contacts), max_tire_gap_m=max_tire_gap,
                                max_pole_gap_m=max_pole_gap, crossings_clear=plan['traffic']['crossings_clear'],
                                shared_between_before_and_after=True)
        if 'streetlight_review' in plan['traffic']:
            proof['traffic']['streetlight_source_markers'] = len(review)
    if 'refinements' in plan:
        proof['refinements'] = dict(parking_lots=plan['refinements']['parking_lots'],
                                    parked_vehicles=sum(contact['surface'] == 'PARKING_PAVEMENT' for contact in contacts) // 4)
    if 'area' in plan:
        proof['area'] = plan['area']
    if 'official_sources' in plan:
        proof['official_sources'] = plan['official_sources']
    if 'road_surface_source' in plan:
        proof['road_surface_source'] = plan['road_surface_source']
    if 'parking_occupancy' in plan:
        proof['parking_occupancy'] = plan['parking_occupancy']
    if 'vehicle_signal_placement' in plan:
        proof['vehicle_signal_placement'] = plan['vehicle_signal_placement']
    if surface_detail:
        proof['surface_detail'] = dict(road_continuations=surface_detail['road_continuations'],
                                       curb_faces=curb_faces, procedural_pavement=True)
    return surfaces, planting, traffic, surface_objects, ground, proof


def main():
    plan_path = Path(sys.argv[sys.argv.index('--') + 1]).resolve()
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    out = plan_path.parent
    target_file = out / 'street_pilot.blend'
    if target_file.exists():
        raise FileExistsError(target_file)
    before = bpy.data.scenes['01_BEFORE']
    after = bpy.data.scenes['02_AFTER']
    excluded = set(plan.get('excluded_building_ids', []))
    if excluded:
        for obj in list(bpy.data.objects):
            if obj.get('building_id') in excluded:
                bpy.data.objects.remove(obj, do_unlink=True)
    surfaces, planting, traffic, surface_objects, ground, proof = add_layers(plan, before, after)
    surface_detail = plan.get('surface_detail')

    eye_x, eye_y = plan['camera_eye']
    focus_x, focus_y = plan['camera_target']
    eye = (eye_x, eye_y, ground(eye_x, eye_y) + 1.7)
    focus = (focus_x, focus_y, ground(focus_x, focus_y) + .6)

    def camera(name, position, target):
        data = bpy.data.cameras.new(name)
        obj = bpy.data.objects.new(name, data)
        surfaces.objects.link(obj)
        obj.location = position
        obj.rotation_euler = (Vector(target) - obj.location).to_track_quat('-Z', 'Y').to_euler()
        data.clip_start = .05
        data.clip_end = 1300
        return obj

    street_camera = camera('CAM_STREET_EYE_1_7M', eye, focus)
    street_camera.data.lens = 30
    overview_camera = camera('CAM_PILOT_ORTHO', (focus_x - 4, focus_y - 12, 650), (focus_x - 4, focus_y - 12, 0))
    overview_camera.data.type = 'ORTHO'
    overview_camera.data.ortho_scale = 260
    traffic_camera = None
    if traffic is not None:
        extents = surface_objects['ROAD'].bound_box
        mid_x = (min(p[0] for p in extents) + max(p[0] for p in extents)) / 2
        mid_y = (min(p[1] for p in extents) + max(p[1] for p in extents)) / 2
        overview_camera.location.x = mid_x
        overview_camera.location.y = mid_y
        overview_camera.data.ortho_scale = 340
        target_car = min((car for car in plan['traffic']['vehicles'] if 'surface' not in car), key=lambda car:
                         (car['xy_m'][0] - focus_x)**2 + (car['xy_m'][1] - focus_y)**2)
        tx,ty = target_car['xy_m']
        traffic_camera = camera('CAM_TRAFFIC_EYE', (eye_x, eye_y, ground(eye_x, eye_y)+1.89),
                                (tx,ty,ground(tx,ty)+1.2))
        traffic_camera.data.lens = 29
    refinement_camera = None
    curb_camera = None
    if 'refinements' in plan:
        frame = plan['refinements']['frame']
        overview_camera.location.x, overview_camera.location.y = frame['center_xy_m']
        overview_camera.data.ortho_scale = frame['width_m']
        refinement_camera = camera('CAM_JUNCTION_REFINEMENTS', (353, -22, ground(353, -22) + 26),
                                   (302, 9, ground(302, 9) + 1.7))
        refinement_camera.data.lens = 29
    if surface_detail and surface_detail['camera']:
        cx, cy = surface_detail['camera']['eye']
        tx, ty = surface_detail['camera']['aim']
        curb_camera = camera('CAM_CURB_EYE', (cx, cy, ground(cx, cy) + 1.90),
                            (tx, ty, ground(tx, ty) + .52))
        curb_camera.data.lens = 27

    detail_camera = None
    detail = plan.get('vegetation', {}).get('detail_camera')
    if detail is not None:
        tree = next(t for t in plan['vegetation']['trees'] if t['id'] == detail['target_id'])
        x, y = detail['eye_xy_m']
        tx, ty = tree['xy_m']
        detail_camera = camera('CAM_VEGETATION_NEAR', (x, y, ground(x, y) + 1.89),
                               (tx, ty, ground(tx, ty) + tree['height_m'] * .53))
        detail_camera.data.lens = 25

    bpy.context.preferences.filepaths.save_version = 0
    bpy.context.window.scene = before
    before.camera = traffic_camera or street_camera
    after.camera = before.camera
    configure_street_overview()
    bpy.ops.wm.save_as_mainfile(filepath=str(target_file), compress=True)

    before.cycles.samples = 8
    before.render.resolution_x = 1024
    before.render.resolution_y = 720
    before.render.resolution_percentage = 100
    before.render.image_settings.file_format = 'PNG'
    previews = [('street_before', street_camera, False, False), ('street_roads', street_camera, True, False),
                ('pilot_ortho', overview_camera, True, planting is not None)]
    if planting is not None:
        previews.append(('street_vegetation', street_camera, True, True))
    if detail_camera is not None:
        previews.append(('vegetation_detail', detail_camera, True, True))
    if traffic_camera is not None:
        previews.append(('street_traffic', traffic_camera, True, planting is not None))
    if refinement_camera is not None:
        previews.append(('junction_refinements', refinement_camera, True, planting is not None))
    if curb_camera is not None:
        previews.append(('curb_eye', curb_camera, True, planting is not None))
    for name, cam, roads_visible, planting_visible in previews:
        surfaces.hide_render = not roads_visible
        if planting is not None:
            planting.hide_render = not planting_visible
        if traffic is not None:
            traffic.hide_render = name not in {'pilot_ortho','street_traffic','junction_refinements','curb_eye'}
        before.camera = cam
        before.render.filepath = str(out / f'{name}.png')
        bpy.ops.render.render(write_still=True)
    proof.update(street_camera_height_above_terrain_m=1.7, blend=target_file.name,
                 textures_packed=all(i.packed_file is not None for i in bpy.data.images if i.source == 'FILE' and i.users))
    (out / 'verification.json').write_text(json.dumps(proof, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
