"""Procedural broadleaf trees with tapered branches and individual leaf surfaces."""
import math
import random

import bpy
from mathutils import Vector


def build_prototype(index, bark, foliage):
    rng = random.Random(1159 + index)
    vertices, faces, indices = [], [], []
    branch_tips = []

    def face(corners, mat_index):
        start = len(vertices)
        vertices.extend(corners)
        faces.append(tuple(range(start, start + len(corners))))
        indices.append(mat_index)

    def branch(points, radii, divisions=7):
        root = len(vertices)
        previous_axis = None
        for i, point in enumerate(points):
            tangent = Vector(points[min(i + 1, len(points) - 1)]) - Vector(points[max(i - 1, 0)])
            tangent.normalize()
            axis = tangent.orthogonal().normalized() if previous_axis is None else (
                previous_axis - tangent * previous_axis.dot(tangent)).normalized()
            previous_axis = axis
            normal = tangent.cross(axis)
            for j in range(divisions):
                theta = math.tau * j / divisions
                vertices.append(Vector(point) + radii[i] * (math.cos(theta) * axis + math.sin(theta) * normal))
        for i in range(len(points) - 1):
            for j in range(divisions):
                start = root + i * divisions
                following = (j + 1) % divisions
                faces.append((start+j, start+following, start+divisions+following, start+divisions+j))
                indices.append(0)
        tip = root + (len(points) - 1) * divisions
        faces.append(tuple(tip + j for j in range(divisions)))
        indices.append(0)

    trunk_bend = rng.uniform(-.25, .25)
    branch([(0, 0, -.06), (0, 0, .7), (trunk_bend/3, 0, 2), (trunk_bend, .12, 3.9),
            (trunk_bend * 1.35, .05, 5.4), (trunk_bend * 1.5, -.06, 6.55)],
           [.25, .185, .138, .085, .038, .012], divisions=10)
    for i in range(11):
        angle = (i * 2.39996 + rng.uniform(-.24, .24) + index) % math.tau
        dx, dy = math.cos(angle), math.sin(angle)
        height = 2.5 + i * .30 + rng.uniform(-.18, .18)
        length = rng.uniform(1.35, 2.1) * (1.1 - .45 * (i / 11) ** 2)
        start = Vector((trunk_bend * height / 4, .08, height))
        elbow = start + Vector((dx * length * .44, dy * length * .44, .38))
        tip = start + Vector((dx * length, dy * length, rng.uniform(.5, 1.1)))
        branch([start, elbow, tip], [rng.uniform(.057, .093), .034, .009])
        branch_tips.append((tip, .54, .52))
        for side in (-1, 1):
            a = angle + side * rng.uniform(.48, 1.15)
            shoot = elbow.lerp(tip, .4)
            end = shoot + Vector((math.cos(a) * .7, math.sin(a) * .7, rng.uniform(.50, .83)))
            branch([shoot, shoot.lerp(end, .52) + Vector((0, 0, .05)), end], [.029, .015, .005], divisions=5)
            branch_tips.append((end, rng.uniform(.46, .67), rng.uniform(.40, .68)))
    branch_tips.append((Vector((trunk_bend * 1.5, -.06, 6.45)), .64, .55))

    for center, width, depth in branch_tips:
        for _ in range(132):
            direction = Vector(tuple(rng.gauss(0, 1) for _ in range(3))).normalized()
            radial = rng.random() ** .43
            position = center + Vector((direction.x * width, direction.y * width, direction.z * depth)) * radial
            azimuth = rng.uniform(0, math.tau)
            tilt = rng.uniform(-.78, .78)
            axis = Vector((math.cos(azimuth), math.sin(azimuth), tilt)).normalized() * rng.uniform(.065, .108)
            across = Vector((-math.sin(azimuth), math.cos(azimuth), rng.uniform(-.35, .35))).normalized() * rng.uniform(.034, .059)
            front = position + axis
            rear = position - axis
            center_raised = position + Vector((0, 0, .018))
            mat_index = rng.choices((1, 2, 3, 4), (23, 37, 30, 10))[0]
            face((rear, position + across, front, center_raised), mat_index)
            face((rear, center_raised, front, position - across), mat_index)

    mesh = bpy.data.meshes.new(f'Broadleaf_prototype_{index}')
    mesh.from_pydata(vertices, [], faces)
    mesh.materials.append(bark)
    for value in foliage:
        mesh.materials.append(value)
    for polygon, index in zip(mesh.polygons, indices):
        polygon.material_index = index
        polygon.use_smooth = index == 0
    mesh.update()
    return mesh


def place_trees(trees, collection, ground, material):
    bark = material('BROADLEAF_BARK', (.105, .061, .038), .92, True)
    greens = [(.032, .085, .019), (.052, .130, .025), (.077, .169, .040), (.127, .205, .051)]
    foliage = [material(f'BROADLEAF_LEAVES_{i}', color, .73, False) for i, color in enumerate(greens)]
    meshes = {}
    for tree in trees:
        index = tree['prototype']
        if index not in meshes:
            meshes[index] = build_prototype(index, bark, foliage)
    for tree in trees:
        x, y = tree['xy_m']
        obj = bpy.data.objects.new(tree['id'], meshes[tree['prototype']])
        obj.location = (x, y, ground(x, y))
        obj.rotation_euler.z = tree['yaw_rad']
        horizontal = tree['crown_radius_m'] / 2.55
        obj.scale = (horizontal, horizontal, tree['height_m'] / 7.05)
        obj['role'] = 'vegetation'
        obj['placement'] = tree['placement']
        obj['latitude'], obj['longitude'] = tree['latitude'], tree['longitude']
        collection.objects.link(obj)
