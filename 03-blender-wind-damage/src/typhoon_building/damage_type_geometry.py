"""Blender geometry helpers for the photo-derived damage appearance pilot."""
import math
from mathutils import Vector
from roof_geometry import split_roof


def beam_polys(a,b,width=.08,depth=None):
    depth=depth or width;direction=(b-a).normalized();u=direction.cross(Vector((0,0,1)))
    if u.length<.01:u=Vector((1,0,0))
    u.normalize();v=direction.cross(u).normalized();points=[]
    for p in [a,b]:
        for su,sv in [(-1,-1),(-1,1),(1,-1),(1,1)]:points.append(p+u*su*width/2+v*sv*depth/2)
    return [dict(v=[points[i] for i in f]) for f in [(0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3)]]


def tessellate(poly,pitch=.16):
    """Piecewise linear interpolation retains source UVs before deformation."""
    output=[];vs=poly['v'];uv=poly['uv']
    for j in range(1,len(vs)-1):
        corners=[vs[0],vs[j],vs[j+1]];tex=[uv[0],uv[j],uv[j+1]]
        n=max(1,math.ceil(max((corners[a]-corners[b]).length for a,b in [(0,1),(0,2),(1,2)])/pitch))
        def at(i,k):
            a=i/n;b=k/n;return corners[0]*(1-a-b)+corners[1]*a+corners[2]*b,tex[0]*(1-a-b)+tex[1]*a+tex[2]*b
        for i in range(n):
            for k in range(n-i):
                triangles=[[(i,k),(i+1,k),(i,k+1)]]
                if i+k<n-1:triangles.append([(i+1,k),(i+1,k+1),(i,k+1)])
                for tri in triangles:
                    verts,uvs=zip(*(at(*q) for q in tri));output.append(dict(poly,v=list(verts),uv=list(uvs)))
    return output


def fold_panels(polys,wind,variation=.0):
    dots=[v.dot(wind) for p in polys for v in p['v']];start=min(dots);length=max(dots)-start;result=[]
    # Integrate successive hinge angles: final segment can turn back toward the roof.
    knots=[0,.22,.48,.75,1];angles=[0,.35+variation,1.35+variation,2.35+variation]
    for poly in polys:
        for p in tessellate(poly):
            changed=[]
            for v in p['v']:
                t=(v.dot(wind)-start)/max(length,1e-6);new_s=0.;rise=0.
                for i,angle in enumerate(angles):
                    ds=max(0,min(t,knots[i+1])-knots[i])*length;new_s+=ds*math.cos(angle);rise+=ds*math.sin(angle)
                q=v+wind*(new_s-t*length);q.z+=rise;changed.append(q)
            result.append(dict(p,v=changed))
    return result


def facade_opening(polys):
    """One visual wall-envelope-loss example; geometry/material assumptions remain explicit."""
    walls=[p for p in polys if abs(p['normal_z'])<.08]
    view=Vector((.68,-.73,0)).normalized()
    best=max(walls,key=lambda p:p['normal'].dot(view))
    normal=Vector((best['normal'].x,best['normal'].y,0)).normalized();axis=Vector((-normal.y,normal.x,0));distance=normal.dot(best['v'][0])
    selected=[p for p in walls if p['normal'].dot(normal)>.995 and abs(normal.dot(p['v'][0])-distance)<.04]
    ids={p['index'] for p in selected};flat=[]
    for p in selected:flat.append(dict(p,v=[Vector((v.dot(axis),v.z,v.dot(normal))) for v in p['v']]))
    points=[v for p in flat for v in p['v']];umin=min(v.x for v in points);umax=max(v.x for v in points);top=min(max(v.y for v in points)-.28,4.45)
    pieces=split_roof(flat,.65,.6);retained=[p for p in polys if p['index'] not in ids];removed=[]
    def world(p):return dict(p,v=[axis*v.x+Vector((0,0,v.y))+normal*v.z for v in p['v']])
    for ps in pieces.values():
        center=sum((v for p in ps for v in p['v']),Vector())/sum(len(p['v']) for p in ps)
        cut=umin+.12*(umax-umin)<center.x<umin+.86*(umax-umin) and 1.0<center.y<top+.15*math.sin(center.x*4)
        (removed if cut else retained).extend(world(p) for p in ps)
    return retained,removed,dict(normal=normal,axis=axis,distance=distance,umin=umin+.12*(umax-umin),umax=umin+.86*(umax-umin),top=top,source_faces=sorted(ids))
