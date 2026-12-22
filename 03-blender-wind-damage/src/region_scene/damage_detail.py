"""Shared appearance details, adapted from the reviewed single-building presets.

All added structure is an explicit visual assumption, scaled to source geometry.
This module intentionally imports only Blender-bundled modules, never runtime.py.
"""
import math,random
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from blender_geometry import flat_material
from roof_geometry import area,split_roof
from damage_type_geometry import beam_polys


def projected_area(points):
    pairs = zip(points, (*points[1:], points[0]))
    return abs(sum(a[0]*b[1] - a[1]*b[0] for a, b in pairs)) / 2


def debris_panels(faces, rng):
    """Retain the silhouette and texture coordinates of pieces torn from the source."""
    usable = [face for face in faces if .10 <= area(face) <= 2.5]
    panels = []
    for face in rng.sample(usable, min(96, len(usable))):
        vertices = face['v']
        center = sum(vertices, Vector()) / len(vertices)
        u = max((b-a for a, b in zip(vertices, (*vertices[1:], vertices[0]))),
                key=lambda edge: edge.length_squared).normalized()
        v = face['normal'].cross(u).normalized()
        outline = [(u.dot(point-center), v.dot(point-center)) for point in vertices]
        flat_area = projected_area(outline)
        if flat_area > .08:
            panels.append((outline, flat_area, face['uv'], 3 + face.get('mat', 0)))
    return panels


def loose_fragment(rng):
    """Produce irregular panel flakes and elongated pieces of framing."""
    component = rng.randrange(3)
    aspect = rng.uniform(2.7, 5.2) if component == 0 else rng.uniform(.55, 2.25)
    notch = rng.uniform(.12, .52)
    outline = [(-.5*aspect, -.5), (.36*aspect, -.5), (.5*aspect, -.5+notch),
               (.32*aspect, .47), (-.25*aspect, .5), (-.5*aspect, .38-notch)]
    return outline, projected_area(outline), None, component


class DebrisGround:
    """Scatter fragments continuously and use a spatial index for collision checks."""

    bucket_size = 4.

    def __init__(self, building_bounds, extent):
        self.half = extent / 2
        self.occupied = {}
        for bounds in building_bounds:
            self.reserve(bounds)

    def buckets(self, bounds):
        west, south, east, north = [math.floor(value/self.bucket_size) for value in bounds]
        for x in range(west, east+1):
            for y in range(south, north+1):
                yield x, y

    def reserve(self, bounds):
        for key in self.buckets(bounds):
            self.occupied.setdefault(key, []).append(bounds)

    def is_open(self, bounds):
        west, south, east, north = bounds
        if west < -self.half or south < -self.half or east > self.half or north > self.half:
            return False
        return not any(west < e and east > w and south < n and north > s
                       for key in self.buckets(bounds) for w, s, e, n in self.occupied.get(key, ()))

    def fragments(self, bounds, footprint_area, target_area, origin, angle, rng, ground_at, source_faces):
        if target_area <= 0:
            return [], 0.
        west, south, east, north = bounds
        cx, cy = (west + east) / 2, (south + north) / 2
        length = math.sqrt(footprint_area)
        reach = max(5., min(38., 2.25 * length))
        dx, dy = math.cos(angle), math.sin(angle)
        half_x, half_y = (east-west)/2, (north-south)/2
        downwind_edge = abs(dx)*half_x + abs(dy)*half_y
        lateral_edge = abs(dy)*half_x + abs(dx)*half_y
        spread = max(1.4, .20*length)
        piles = [(downwind_edge + rng.uniform(.3, 3.7), rng.uniform(-1.0, 1.0)*lateral_edge)
                 for _ in range(3)]
        panels = debris_panels(source_faces, rng)
        pieces, remaining = [], target_area
        misses = 0
        while remaining > 1e-8 and misses < 160:
            draw = rng.random()
            limits = (.08, .65) if draw < .55 else ((.55, 2.1) if draw < .93 else (1.65, 3.8))
            piece_area = min(remaining, rng.uniform(*limits))
            outline, flat_area, uv, material = rng.choice(panels) if panels and rng.random() < .67 else loose_fragment(rng)
            multiplier = math.sqrt(piece_area/flat_area)
            rotation = rng.uniform(-math.pi,math.pi)
            c, s = multiplier*math.cos(rotation), multiplier*math.sin(rotation)
            rotated = [(c*u-s*v, s*u+c*v) for u,v in outline]
            xs, ys = zip(*rotated)
            left, right, bottom, top = min(xs),max(xs),min(ys),max(ys)
            for attempt in range(28):
                if attempt < 8 and rng.random() < .82:
                    along, across = rng.choice(piles)
                    along += rng.gauss(0,spread)
                    across += rng.gauss(0,spread)
                    x,y = cx + dx*along - dy*across, cy + dy*along + dx*across
                else:
                    bearing = rng.vonmisesvariate(angle, .9)
                    u,v = math.cos(bearing),math.sin(bearing)
                    edge = 1/max(abs(u)/max(half_x,.01), abs(v)/max(half_y,.01))
                    distance = edge + reach*rng.random()**1.8
                    x,y = cx + u*distance, cy + v*distance
                clearance = .018
                extent = (x+left-clearance, y+bottom-clearance, x+right+clearance, y+top+clearance)
                if not self.is_open(extent):
                    continue
                z = ground_at(x,y) if ground_at else origin.z
                if z is None:
                    continue
                tilt_x, tilt_y = rng.uniform(-.18,.18), rng.uniform(-.18,.18)
                lift = rng.uniform(.025,.12) - min(tilt_x*u + tilt_y*v for u,v in rotated)
                vertices = [Vector((x+u-origin.x,y+v-origin.y,z-origin.z+lift+tilt_x*u+tilt_y*v))
                            for u,v in rotated]
                part = dict(v=vertices, mat=material)
                if uv is not None:
                    part['uv'] = uv
                pieces.append(part)
                self.reserve(extent)
                remaining -= piece_area
                misses = 0
                break
            else:
                misses += 1
        return pieces, sum(projected_area(part['v']) for part in pieces)


def rough_material(name,color,metal=0):
    m=flat_material(name,color,metal);n=m.node_tree.nodes;l=m.node_tree.links;p=n['Principled BSDF']
    geo=n.new('ShaderNodeNewGeometry');tex=n.new('ShaderNodeTexNoise');tex.inputs['Scale'].default_value=3.7
    ramp=n.new('ShaderNodeValToRGB');ramp.color_ramp.elements[0].color=(*[x*.58 for x in color],1);ramp.color_ramp.elements[1].color=(*[min(1,x*1.2) for x in color],1)
    l.new(geo.outputs['Position'],tex.inputs['Vector']);l.new(tex.outputs['Fac'],ramp.inputs[0]);l.new(ramp.outputs['Color'],p.inputs['Base Color'])
    bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.22;bump.inputs['Distance'].default_value=.025
    l.new(tex.outputs['Fac'],bump.inputs['Height']);l.new(bump.outputs['Normal'],p.inputs['Normal']);return m

def roof_system(properties):
    text=' '.join(str(properties.get(k) or '') for k in ['roofCdNm','etcRoof'])
    if any(s in text for s in ['금속','강판','아연','철판','판넬','패널','샌드위치']):return 'metal_sheet'
    if any(s in text for s in ['콘크리트','슬라브','스라브']):return 'concrete_slab'
    if any(s in text for s in ['기와','슬레이트']):return 'tile_or_slate'
    return 'unknown'

class RoofFrame:
    def __init__(self,roof):
        pts=[v for p in roof for v in p['v']];self.center=sum(pts,Vector())/len(pts)
        xx=sum((v.x-self.center.x)**2 for v in pts);yy=sum((v.y-self.center.y)**2 for v in pts);xy=sum((v.x-self.center.x)*(v.y-self.center.y) for v in pts)
        a=.5*math.atan2(2*xy,xx-yy);self.u=Vector((math.cos(a),math.sin(a),0));self.v=Vector((-math.sin(a),math.cos(a),0))
        local=[self.to_local(v) for v in pts];self.x0=min(v.x for v in local);self.x1=max(v.x for v in local);self.y0=min(v.y for v in local);self.y1=max(v.y for v in local)
        verts=[];faces=[]
        for p in roof:
            for i in range(1,len(p['v'])-1):
                start=len(verts);verts.extend([p['v'][0],p['v'][i],p['v'][i+1]]);faces.append((start,start+1,start+2))
        self.bvh=BVHTree.FromPolygons(verts,faces,all_triangles=True);self.zmax=max(v.z for v in pts)
    def to_local(self,p):
        q=p-self.center;return Vector((q.dot(self.u),q.dot(self.v),p.z))
    def to_world(self,p):
        q=self.center+self.u*p.x+self.v*p.y;q.z=p.z;return q
    def hit(self,x,y):
        q=self.to_world(Vector((x,y,self.zmax+10)));return self.bvh.ray_cast(q,Vector((0,0,-1)))[0]
    def cells(self,roof,system):
        local=[dict(p,v=[self.to_local(v) for v in p['v']]) for p in roof]
        width,length=(.60,1.60) if system=='metal_sheet' else (.55,.70)
        raw=split_roof(local,width,length)
        return {k:[dict(p,v=[self.to_world(v) for v in p['v']]) for p in ps] for k,ps in raw.items()}
    def damage_score(self,ds,offset,angle,seed):
        fx=(self.x0+self.x1)/2+offset[0]*(self.x1-self.x0);fy=(self.y0+self.y1)/2+offset[1]*(self.y1-self.y0)
        du,dv=math.cos(angle),math.sin(angle);phase=seed%1000/79
        def score(point,key):
            q=self.to_local(point);along=(q.x-fx)*du+(q.y-fy)*dv;across=-(q.x-fx)*dv+(q.y-fy)*du
            wave=.45*math.sin(along*1.15+phase)+.24*math.sin(along*2.7-across*.8+phase)
            if ds=='DS03':return abs(across-wave)*1.8+.16*abs(along)+.12*math.sin(q.x*5+q.y*3+phase)
            # Weather-side, ragged sheet/finish losses instead of round islands.
            return (q.x*du+q.y*dv)+.55*math.sin(q.x*1.3+q.y*.65+phase)+.25*math.sin(q.y*3.2+phase)+(0 if ds=='DS01' else .15*abs(along))
        return score

def structure(frame,system):
    """Two-direction roof members plus source-size-derived columns."""
    parts=[];counts={'roof_member_segments':0,'columns':0}
    spacing=.7 if system=='concrete_slab' else .85;width=.035 if system=='concrete_slab' else .065
    for axis in [0,1]:
        lo,hi=(frame.y0,frame.y1) if axis==0 else (frame.x0,frame.x1);start,end=(frame.x0,frame.x1) if axis==0 else (frame.y0,frame.y1)
        lines=max(2,min(32,math.ceil((hi-lo)/spacing)));steps=max(12,min(110,math.ceil((end-start)/.35)))
        for j in range(lines):
            fixed=lo+(hi-lo)*(j+.5)/lines;previous=None
            for i in range(steps+1):
                moving=start+(end-start)*i/steps;x,y=(moving,fixed) if axis==0 else (fixed,moving);hit=frame.hit(x,y)
                if hit is not None:hit.z-=.15+.07*axis
                if hit is not None and previous is not None and (hit-previous).length<max((end-start)/steps*1.8,.5):
                    parts.extend(beam_polys(previous,hit,width));counts['roof_member_segments']+=1
                previous=hit
    columns=[]
    for fx,fy in [(.18,.18),(.82,.18),(.18,.82),(.82,.82)]:
        hit=frame.hit(frame.x0+(frame.x1-frame.x0)*fx,frame.y0+(frame.y1-frame.y0)*fy)
        if hit is not None and hit.z>.5:
            columns.extend(beam_polys(Vector((hit.x,hit.y,.12)),Vector((hit.x,hit.y,hit.z-.2)),.13 if system=='concrete_slab' else .11));counts['columns']+=1
    return parts,columns,counts


def low_remnants(frame,seed,system):
    rng=random.Random(seed);parts=[];number=min(32,max(12,int((frame.x1-frame.x0)*(frame.y1-frame.y0)/4)))
    for i in range(number):
        for _ in range(80):
            x=rng.uniform(frame.x0,frame.x1);y=rng.uniform(frame.y0,frame.y1)
            hit=frame.hit(x,y)
            if hit is not None:break
        else:continue
        a=Vector((hit.x,hit.y,rng.uniform(.06,.20)));b=a+Vector((rng.uniform(-.65,.65),rng.uniform(-.65,.65),rng.uniform(.15,.65)))
        parts.extend(beam_polys(a,b,.17 if system=='concrete_slab' else .10))
    return parts
