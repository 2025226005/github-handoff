"""Orthophoto labels for building grades and visible streetscape objects."""

from severity_masks import GRADE_IDS, PALETTE, UNDAMAGED_ID

SCHEMA = 'building_and_streetscape_v2'
IDS = {
    0: 'background',
    1: 'minor_building_damage',
    2: 'major_building_or_facility_damage',
    3: 'destroyed_building',
    4: 'undamaged_building_or_streetscape_object',
}
OBJECT_CLASSES = ('tree', 'streetlight', 'traffic_signal', 'vehicle')
RENDER_IDS = {'vegetation': 1, 'streetlight': 2, 'traffic_signal': 3, 'vehicle': 4, 'vehicle_wheel': 4}
DEBRIS_INDEX = 5
DAMAGED_OFFSET = 4
# Internal render colors retain type and state for visibility checks before mapping to the five output IDs.
RENDER_COLORS = [
    (0, 0, 0), (0, 255, 0), (0, 0, 255), (255, 0, 255), (255, 0, 0), (0, 255, 255),
    (255, 255, 0), (255, 255, 255), (255, 128, 0),
]
RAW = 'combined_objects_raw_ortho.png'
MASK = 'combined_mask_ids_ortho.png'
COLOR = 'combined_mask_color_ortho.png'
DEFINITION = 'combined_mask_definition.json'
SEMANTICS = ('Building grades use the visible pre-disaster building silhouette. Visible post-disaster '
             'trees and intact facilities use the existing undamaged ID 4. Damaged facilities use the existing '
             'major damage ID 2. Visible objects override the building label at their pixels. Visible debris has ID 0.')


def definition():
    return dict(schema=SCHEMA, ids=IDS, palette=PALETTE, semantics=SEMANTICS)


def is_debris(obj):
    return obj.get('damage_class') == 6 or obj.get('role') in {'debris', 'damage_debris'}


def object_index(obj):
    if is_debris(obj):
        return DEBRIS_INDEX
    index = RENDER_IDS.get(obj.get('role'), 0)
    if index > 1 and obj.get('damage_state') == 1:
        return index + DAMAGED_OFFSET
    return index


def render_objects(scene, camera, path):
    import bpy

    layer = scene.view_layers[0]
    material = bpy.data.materials.new('COMBINED_OBJECT_MASK')
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    index = tree.nodes.new('ShaderNodeObjectInfo')
    normalize = tree.nodes.new('ShaderNodeMath')
    normalize.operation = 'MULTIPLY'
    max_index = len(RENDER_COLORS) - 1
    normalize.inputs[1].default_value = 1 / max_index
    ramp = tree.nodes.new('ShaderNodeValToRGB')
    ramp.color_ramp.interpolation = 'CONSTANT'
    entries = ramp.color_ramp.elements
    entries.remove(entries[1])
    entries[0].color = (0, 0, 0, 1)
    def srgb_to_linear(channel):
        value = channel / 255
        return value / 12.92 if value <= .04045 else ((value + .055) / 1.055) ** 2.4

    for code, color in enumerate(RENDER_COLORS[1:], 1):
        entries.new((code - .5) / max_index).color = (*(srgb_to_linear(channel) for channel in color), 1)
    emission = tree.nodes.new('ShaderNodeEmission')
    tree.links.new(index.outputs['Object Index'], normalize.inputs[0])
    tree.links.new(normalize.outputs[0], ramp.inputs['Fac'])
    tree.links.new(ramp.outputs['Color'], emission.inputs[0])
    tree.links.new(emission.outputs[0], tree.nodes.new('ShaderNodeOutputMaterial').inputs['Surface'])

    world = bpy.data.worlds.new('COMBINED_OBJECT_MASK_WORLD')
    world.use_nodes = True
    world.node_tree.nodes['Background'].inputs['Strength'].default_value = 0
    objects = [(obj, obj.pass_index) for obj in scene.objects if obj.type == 'MESH']
    window = bpy.context.window
    previous_scene = window.scene
    old_render = scene.camera, scene.render.filepath, scene.cycles.samples, scene.cycles.use_denoising
    old_shader = scene.world, layer.material_override, scene.view_settings.view_transform, scene.view_settings.look
    try:
        window.scene = scene
        scene.camera = camera
        scene.render.filepath = str(path)
        scene.cycles.samples = 1
        scene.cycles.use_denoising = False
        scene.world = world
        layer.material_override = material
        scene.view_settings.view_transform = 'Standard'
        scene.view_settings.look = 'None'
        for obj, _ in objects:
            obj.pass_index = object_index(obj)
        bpy.ops.render.render(write_still=True, layer=layer.name)
    finally:
        for obj, previous_index in objects:
            obj.pass_index = previous_index
        scene.camera, scene.render.filepath, scene.cycles.samples, scene.cycles.use_denoising = old_render
        scene.world, layer.material_override, scene.view_settings.view_transform, scene.view_settings.look = old_shader
        window.scene = previous_scene
        bpy.data.worlds.remove(world)
        bpy.data.materials.remove(material)


def package_mask(out):
    import numpy as np
    from PIL import Image
    from runtime import write_json

    with (Image.open(out / 'building_damage_mask_ids_ortho.png') as building,
          Image.open(out / RAW) as render):
        if building.mode != 'L' or building.size != render.size:
            raise ValueError('Combined mask and building mask must be aligned.')
        ids = np.array(building)
        if ids.max() > 4:
            raise ValueError('Expected whole-building grades with IDs 0 through 4.')
        raw = np.asarray(render.convert('RGB'))

    colors = np.asarray(RENDER_COLORS, dtype=np.int32)
    objects = np.empty(ids.shape, dtype=np.uint8)
    for start in range(0, len(ids), 96):
        rows = slice(start, start + 96)
        delta = raw[rows, :, None, :] - colors
        objects[rows] = (delta * delta).sum(axis=3).argmin(axis=2)
    intact = (objects > 0) & (objects < DEBRIS_INDEX)
    damaged = objects > DEBRIS_INDEX
    ids[intact] = UNDAMAGED_ID
    ids[damaged] = GRADE_IDS['major']
    ids[objects == DEBRIS_INDEX] = 0
    Image.fromarray(ids).save(out / MASK)
    Image.fromarray(np.asarray(PALETTE, dtype=np.uint8)[ids]).save(out / COLOR)
    result = definition()
    result['pixels'] = {code: int(np.count_nonzero(ids == code)) for code in IDS}
    render_counts = np.bincount(objects.ravel(), minlength=len(RENDER_COLORS))
    result['object_pixels'] = {
        role: int(render_counts[code] + (render_counts[code + DAMAGED_OFFSET] if code > 1 else 0))
        for code, role in enumerate(OBJECT_CLASSES, 1)
    }
    result['damaged_facility_pixels'] = int(np.count_nonzero(damaged))
    result['excluded_debris_pixels'] = int(np.count_nonzero(objects == DEBRIS_INDEX))
    write_json(out / DEFINITION, result)
    return result
