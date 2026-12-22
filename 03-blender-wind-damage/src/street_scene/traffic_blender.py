"""Build passenger vehicles and street poles in the prepared, shared scenes."""
import math

import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree


class MeshBuilder:
    def __init__(self):
        self.vertices, self.faces, self.slots = [], [], []

    def face(self, points, slot):
        start = len(self.vertices)
        self.vertices.extend(points)
        self.faces.append(tuple(range(start, len(self.vertices))))
        self.slots.append(slot)

    def rings(self, rings, slots, caps=True):
        n = len(rings[0])
        if caps:
            self.face(reversed(rings[0]), slots)
            self.face(rings[-1], slots)
        for a, b in zip(rings, rings[1:]):
            for j in range(n):
                k = (j + 1) % n
                self.face((a[j], a[k], b[k], b[j]), slots if isinstance(slots, int) else slots[j])

    def tube(self, start, end, radius, slot, tip=None, sides=14):
        start, end = Vector(start), Vector(end)
        normal = (end - start).normalized()
        u = normal.orthogonal().normalized()
        v = normal.cross(u)
        circle = [u * math.cos(i * math.tau / sides) + v * math.sin(i * math.tau / sides) for i in range(sides)]
        self.rings([[start + d * radius for d in circle],
                    [end + d * (radius if tip is None else tip) for d in circle]], slot)

    def block(self, center, size, slot, yaw=0):
        x, y, z = size
        local_to_site = Matrix.Rotation(yaw, 3, 'Z')
        origin = Vector(center)
        rings = []
        for along in (-x/2, x/2):
            ring = [(along, -y/2, -z/2), (along, y/2, -z/2), (along, y/2, z/2), (along, -y/2, z/2)]
            rings.append([origin + local_to_site @ Vector(p) for p in ring])
        self.rings(rings, slot)

    def mesh(self, name, materials, smooth=False):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(self.vertices, [], self.faces)
        mesh.materials.clear()
        for material in materials:
            mesh.materials.append(material)
        for polygon, slot in zip(mesh.polygons, self.slots):
            polygon.material_index = slot
            polygon.use_smooth = smooth
        mesh.update()
        return mesh


PAINTS = dict(silver=(.40, .44, .48), navy=(.015, .054, .14), white=(.72, .75, .71),
              maroon=(.26, .023, .036), graphite=(.065, .073, .082), bronze=(.29, .18, .10))


def section(x, width, bottom, top):
    lower = min(.15, (top-bottom)*.32)
    upper = min(.10, (top-bottom)*.32)
    return [(x,-width*.40,bottom),(x,width*.40,bottom),(x,width*.50,bottom+lower),
            (x,width*.50,top-upper),(x,width*.40,top),(x,-width*.40,top),
            (x,-width*.50,top-upper),(x,-width*.50,bottom+lower)]


def car_body(row, materials):
    length, width, height = row['dimensions_m']
    van = row['kind'] == 'van'
    sedan = row['kind'] == 'sedan'
    belt = height * (.61 if sedan else .53)
    builder = MeshBuilder()
    radius = {'sedan': .325, 'suv': .373, 'van': .359}[row['kind']]
    body_sections = [(-.5,.82,-.055),(-.467,.96,-.006),(-.41,1,0),(.41,1,0),(.47,.96,-.04),(.5,.83,-.10)]
    rings = [(x, w, .30, z) for x,w,z in body_sections]
    for axle in (-.302,.302):
        for fraction in (-1,-.78,-.45,0,.45,.78,1):
            x = axle + fraction * (radius + .035) / length
            clearance = radius + math.sqrt(1-fraction**2) * (radius+.025)
            rings.append((x,1,clearance,0))
    builder.rings([section(x*length, w*width, bottom, belt+z) for x,w,bottom,z in sorted(rings)], 0)
    aft = -.43 if van else -.35 if not sedan else -.32
    fore = .32 if van else .28
    roof_aft = aft+.055 if not sedan else -.20
    roof_fore = fore-.105 if van else .10
    low, high = width*.43, width*(.385 if van else .345)
    c = [
        (aft*length,-low,belt-.012),(fore*length,-low,belt-.012),
        (fore*length,low,belt-.012),(aft*length,low,belt-.012),
        (roof_aft*length,-high,height-.045),(roof_fore*length,-high,height-.045),
        (roof_fore*length,high,height-.045),(roof_aft*length,high,height-.045),
    ]
    builder.face([c[i] for i in (4,5,6,7)], 0)
    builder.face([c[i] for i in (1,2,6,5)], 1)
    builder.face([c[i] for i in (3,0,4,7)], 1)
    for bottom_front, bottom_back, top_front, top_back in [(1,0,5,4),(2,3,6,7)]:
        a,b,d,e = (Vector(c[i]) for i in (bottom_back,bottom_front,top_back,top_front))
        for start,end,slot in [(0,.045,0),(.045,.47,1),(.47,.51,2),(.51,.94,1),(.94,1,0)]:
            pts = [a.lerp(b,start),a.lerp(b,end),d.lerp(e,end),d.lerp(e,start)]
            if bottom_front == 2:
                pts.reverse()
            builder.face(pts, slot)
    for side in (-1,1):
        builder.block((length*.479,side*width*.326,belt-.11),(.095,.41,.105),3)
        builder.block((-length*.48,side*width*.34,belt-.095),(.10,.32,.105),4)
        builder.block((length*.18,side*width*.482,belt+.075),(.23,.16,.10),2)
        builder.block((-length*.055,side*width*.5,belt-.085),(.19,.025,.028),5)
    builder.block((length*.498,0,belt-.25),(.025,width*.48,.145),2)
    builder.block((-length*.505,0,belt-.22),(.016,.31,.12),3)
    values = [materials[row['color']], materials['glass'], materials['trim'], materials['white'],
              materials['tail'], materials['steel']]
    return builder.mesh(f'{row["kind"]}_{row["color"]}', values)


def wheel_mesh(radius, width, materials):
    builder = MeshBuilder()
    circle = [(math.cos(i*math.tau/28), math.sin(i*math.tau/28)) for i in range(28)]
    tire_profile = [(-width/2,.83),(-width*.40,.97),(-width*.28,1),(width*.28,1),(width*.40,.97),(width/2,.83)]
    builder.rings([[(x*radius*s, y, z*radius*s) for x,z in circle] for y,s in tire_profile],0)
    for side in (-1,1):
        hub_y = side*(width/2+.002)
        builder.tube((0,hub_y-side*.02,0),(0,hub_y,0),radius*.65,1,sides=28)
        for i in range(6):
            a = i*math.tau/6
            builder.tube((radius*.45*math.cos(a),hub_y, radius*.45*math.sin(a)),
                         (radius*.45*math.cos(a),hub_y+side*.006,radius*.45*math.sin(a)),radius*.107,0,sides=9)
    return builder.mesh(f'Wheel_{radius:.2f}', [materials['rubber'],materials['steel']], smooth=True)


def road_ray(obj):
    obj.data.calc_loop_triangles()
    world = [obj.matrix_world @ v.co for v in obj.data.vertices]
    bvh = BVHTree.FromPolygons(world, [tuple(t.vertices) for t in obj.data.loop_triangles], all_triangles=True)
    top = max(v.z for v in world)+10
    def hit(x,y):
        point = bvh.ray_cast(Vector((x,y,top)),Vector((0,0,-1)))[0]
        if point is None:
            raise ValueError(f'Expected street mesh below point {x:.3f}, {y:.3f}')
        return point.z
    return hit


def street_pole(row, is_signal, materials):
    builder = MeshBuilder()
    angle = row['arm_heading_rad']
    along = Vector((math.cos(angle),math.sin(angle),0))
    top = 5.3 if is_signal else 7.4
    base = Vector((0,0,0))
    builder.tube(base,Vector((0,0,.19)),.17,0,tip=.15)
    builder.tube(Vector((0,0,.15)),Vector((0,0,top)),.105 if is_signal else .092,0,tip=.066 if is_signal else .048)
    reach = row['arm_length_m'] if is_signal else 1.7
    origin = Vector((0,0,top-.20))
    mid = origin+along*min(reach/2, .55)+Vector((0,0,.30))
    tip = origin+along*reach+Vector((0,0,.36))
    builder.tube(origin,mid,.070,0,tip=.063)
    builder.tube(mid,tip,.063,0,tip=.046)
    if is_signal:
        face = row['face_heading_rad']
        front = Vector((math.cos(face),math.sin(face),0))
        across = Vector((-front.y,front.x,0))
        center = tip-Vector((0,0,.30))
        pedestrian = row.get('pedestrian', False)
        width, height = (.38,.76) if pedestrian else (1.20,.37)
        builder.block(center,(.21,width,height),1,face)
        builder.block(center+front*.105,(.065,width+.1,height+.09),1,face)
        bulbs = [(Vector((0,0,.16)),2),(Vector((0,0,-.16)),4)] if pedestrian else [(across*((i-1)*.33),slot) for i,slot in enumerate((2,3,4))]
        for offset, slot in bulbs:
            point = center + offset + front*.127
            builder.tube(point,point+front*.075,.125,1,tip=.126,sides=24)
            builder.tube(point+front*.076,point+front*.087,.099,slot,sides=28)
        values = [materials[key] for key in ('pole','trim','signal_red','signal_amber_off','signal_green_off')]
    else:
        builder.block(tip+along*.16, (.68,.32,.17), 0, angle)
        builder.block(tip+along*.16-Vector((0,0,.087)), (.54,.24,.035), 1, angle)
        values = [materials['pole'],materials['white']]
    return builder.mesh(row['id'], values)


def add_traffic(plan, collection, surfaces, material, ground):
    car_materials = {name: material(f'VEHICLE_{name}', color, .26, False) for name,color in PAINTS.items()}
    palette = dict(glass=(.045,.070,.090), trim=(.018,.020,.022), white=(.81,.83,.77), tail=(.41,.021,.027),
                   steel=(.38,.41,.43), rubber=(.013,.015,.016), pole=(.27,.31,.32), signal_red=(.68,.018,.009),
                   signal_amber_off=(.12,.063,.006), signal_green_off=(.006,.067,.033))
    for name, color in palette.items():
        car_materials[name] = material(f'STREET_{name}', color, .20 if name=='glass' else .51, False)
    red = car_materials['signal_red'].node_tree.nodes.get('Principled BSDF')
    red.inputs['Emission Color'].default_value = (.90,.025,.006,1)
    red.inputs['Emission Strength'].default_value = .65

    required_surfaces = {row.get('surface', 'ROAD') for row in plan['vehicles']}
    required_surfaces.update(row.get('surface', 'SIDEWALK') for row in [*plan['signals'], *plan['lamps']])
    ground_rays = {name: road_ray(surfaces[name]) for name in required_surfaces if name != 'DSM'}
    ground_rays['DSM'] = ground
    body_meshes, wheel_meshes = {}, {}
    contacts, poles = [], []
    for row in plan['vehicles']:
        surface = row.get('surface', 'ROAD')
        road_z = ground_rays[surface]
        x,y = row['xy_m']
        heading = row['heading_rad']
        length,width,_ = row['dimensions_m']
        radius = {'sedan':.325,'suv':.373,'van':.359}[row['kind']]
        wheel_width = .205 if row['kind']=='sedan' else .234
        forward = Vector((math.cos(heading),math.sin(heading),0))
        left = Vector((-forward.y,forward.x,0))
        station = length*.302
        gauge = (width-wheel_width)*.49
        site = Vector((x,y,0))
        supports = {}
        for i in (-1,1):
            for j in (-1,1):
                p = site + forward*(station*i) + left*(gauge*j)
                supports[i,j] = road_z(p.x,p.y)
        mean = sum(supports.values())/4
        rise = (supports[1,-1]+supports[1,1]-supports[-1,-1]-supports[-1,1])/(4*station)
        bank = (supports[-1,1]+supports[1,1]-supports[-1,-1]-supports[1,-1])/(4*gauge)
        along = (forward+Vector((0,0,rise))).normalized()
        up = along.cross(left+Vector((0,0,bank))).normalized()
        across = up.cross(along)
        quaternion = Matrix((along,across,up)).transposed().to_quaternion()
        signature = (row['kind'],row['color'],tuple(row['dimensions_m']))
        if signature not in body_meshes:
            body_meshes[signature] = car_body(row,car_materials)
        obj = bpy.data.objects.new(row['id'],body_meshes[signature])
        obj.location = (x,y,mean)
        obj.rotation_mode = 'QUATERNION'
        obj.rotation_quaternion = quaternion
        obj['role'],obj['kind'] = 'vehicle',row['kind']
        collection.objects.link(obj)
        if radius not in wheel_meshes:
            wheel_meshes[radius] = wheel_mesh(radius,wheel_width,car_materials)
        mount = Matrix.Translation(obj.location) @ quaternion.to_matrix().to_4x4()
        for k,(i,j) in enumerate(supports,1):
            p = mount @ Vector((station*i,gauge*j,0))
            p.z = road_z(p.x,p.y)+radius
            wheel = bpy.data.objects.new(f'{obj.name}_W{k}',wheel_meshes[radius])
            collection.objects.link(wheel)
            wheel.parent = obj
            rotation = Matrix.Rotation(heading,4,'Z')
            wheel.matrix_basis = mount.inverted() @ (Matrix.Translation(p) @ rotation)
            wheel['role'] = 'vehicle_wheel'
            contacts.append(dict(vehicle=obj.name,wheel=wheel.name,surface=surface,x=float(p.x),y=float(p.y),
                                 tire_bottom_z=float(p.z-radius),radius=radius))
    lamp_mesh = None
    for key, role in [('signals','traffic_signal'),('lamps','streetlight')]:
        for row in plan[key]:
            if key == 'signals':
                mesh = street_pole(row, True, car_materials)
            else:
                if lamp_mesh is None:
                    lamp_mesh = street_pole(dict(row, id='STREETLIGHT_MESH', arm_heading_rad=0), False, car_materials)
                mesh = lamp_mesh
            obj = bpy.data.objects.new(row['id'],mesh)
            x,y = row['xy_m']
            surface = row.get('surface', 'SIDEWALK')
            obj.location = (x, y, ground_rays[surface](x,y))
            obj['role'] = role
            obj['support_surface'] = surface
            if key == 'lamps':
                obj.rotation_euler.z = row['arm_heading_rad']
            if 'placement' in row:
                obj['placement_source'] = row['placement']
            if 'source_id' in row:
                obj['source_id'] = str(row['source_id'])
            if 'source_xy_m' in row:
                obj['source_xy_m'] = row['source_xy_m']
                obj['position_correction_m'] = row['correction_m']
            collection.objects.link(obj)
            poles.append(obj)
    return contacts, poles, ground_rays
