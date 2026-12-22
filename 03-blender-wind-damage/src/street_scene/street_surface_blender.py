"""Procedural asphalt/pavers and the vertical faces of measured curb edges."""
import math

import bpy


def apply_surface_pattern(material, color, paved):
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    shader = nodes.get('Principled BSDF')
    coord = nodes.new('ShaderNodeTexCoord').outputs['Object']
    if paved:
        pavers = nodes.new('ShaderNodeTexBrick')
        pavers.inputs['Scale'].default_value = 1
        pavers.inputs['Brick Width'].default_value = .24
        pavers.inputs['Row Height'].default_value = .13
        pavers.inputs['Mortar Size'].default_value = .005
        pavers.inputs['Mortar Smooth'].default_value = .003
        pavers.inputs['Color1'].default_value = tuple(c * .78 for c in color) + (1,)
        pavers.inputs['Color2'].default_value = tuple(c * 1.11 for c in color) + (1,)
        pavers.inputs['Mortar'].default_value = (.061, .060, .057, 1)
        links.new(coord, pavers.inputs['Vector'])
        links.new(pavers.outputs['Color'], shader.inputs['Base Color'])
        bump = nodes.new('ShaderNodeBump')
        bump.invert = True
        bump.inputs['Strength'].default_value = .35
        bump.inputs['Distance'].default_value = .005
        links.new(pavers.outputs['Fac'], bump.inputs['Height'])
        links.new(bump.outputs['Normal'], shader.inputs['Normal'])
        return

    patches = nodes.new('ShaderNodeTexNoise')
    patches.inputs['Scale'].default_value = .42
    patches.inputs['Detail'].default_value = 2.1
    links.new(coord, patches.inputs['Vector'])
    ramp = nodes.new('ShaderNodeValToRGB')
    dark, light = ramp.color_ramp.elements
    dark.position, light.position = .18, .84
    dark.color = tuple(c * .79 for c in color) + (1,)
    light.color = tuple(c * 1.12 for c in color) + (1,)
    links.new(patches.outputs['Fac'], ramp.inputs['Fac'])
    links.new(ramp.outputs['Color'], shader.inputs['Base Color'])


def build_curb(name, segments, base_offset, top_offset, ground, material, collection):
    vertices = []
    faces = []
    for a, b in segments:
        steps = max(1, math.ceil(math.dist(a, b) / .65))
        start = len(vertices)
        for i in range(steps + 1):
            fraction = i / steps
            x, y = (m + (n - m) * fraction for m, n in zip(a, b))
            z = ground(x, y)
            vertices.extend([(x, y, z + base_offset), (x, y, z + top_offset)])
        for i in range(steps):
            current = start + i * 2
            faces.append((current, current + 2, current + 3, current + 1))
    if not faces:
        raise RuntimeError(f'No curb faces were generated for {name}')
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.materials.append(material)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    obj['role'] = 'street_curb'
    collection.objects.link(obj)
    return len(faces)
