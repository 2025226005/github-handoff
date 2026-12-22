"""Original-UV surface partitions and exact source-area selection for grade presets."""
import math
from mathutils import Vector
from roof_geometry import area,clip,split_roof

def centre(polys):
    total=sum(area(p) for p in polys)
    return sum((sum(p['v'],Vector())/len(p['v'])*area(p) for p in polys),Vector())/max(total,1e-12)

def cell_area(cells):return sum(area(p) for ps in cells.values() for p in ps)

def take_area(cells,target,score):
    """Choose disjoint cells; UV-clip the final cell to meet the source-area budget."""
    if target<0 or target>cell_area(cells)+1e-5:raise ValueError('Area budget exceeds available original surface')
    remaining=dict(cells);chosen={};left=target
    for key in sorted(cells,key=lambda k:score(centre(cells[k]),k)):
        if left<1e-6:break
        ps=remaining.pop(key);a=sum(area(p) for p in ps)
        if a<=left+1e-6:
            chosen[key]=ps;left-=a;continue
        vs=[v for p in ps for v in p['v']];axis=max(range(3),key=lambda j:max(v[j] for v in vs)-min(v[j] for v in vs))
        low=min(v[axis] for v in vs);high=max(v[axis] for v in vs)
        def pieces(value,greater):
            output=[]
            for p in ps:
                q=clip(list(zip(p['v'],p['uv'])),axis,value,greater)
                if len(q)<3:continue
                result=dict(p,v=[v for v,u in q],uv=[u for v,u in q])
                if area(result)>1e-9:output.append(result)
            return output
        for _ in range(36):
            mid=(low+high)/2
            if sum(area(p) for p in pieces(mid,False))<left:low=mid
            else:high=mid
        cut=(low+high)/2;chosen[key]=pieces(cut,False);remaining[key]=pieces(cut,True);left=0
    original=cell_area(cells);actual=cell_area(chosen)
    if abs(actual-target)>max(1e-4,original*1e-6):raise ValueError(f'Area budget mismatch: {actual} versus {target}')
    if abs(actual+cell_area(remaining)-original)>max(1e-4,original*1e-6):raise ValueError('Partition changed original area')
    return chosen,remaining

def wall_grid(walls,pitch=.5):
    """Flatten each actual facade plane before reusing the UV-preserving grid."""
    groups={}
    for p in walls:
        normal=p['normal'];normal=Vector((normal.x,normal.y,0)).normalized();distance=normal.dot(p['v'][0])
        key=tuple(round(x,3) for x in normal)+ (round(distance,2),)
        groups.setdefault(key,[]).append(p)
    output={}
    for gi,ps in enumerate(groups.values()):
        normal=Vector((ps[0]['normal'].x,ps[0]['normal'].y,0)).normalized();axis=Vector((-normal.y,normal.x,0))
        flat=[dict(p,v=[Vector((v.dot(axis),v.z,v.dot(normal))) for v in p['v']]) for p in ps]
        for key,parts in split_roof(flat,pitch,pitch).items():
            output[(gi,*key)]=[dict(p,v=[axis*v.x+Vector((0,0,v.y))+normal*v.z for v in p['v']]) for p in parts]
    if abs(cell_area(output)-sum(area(p) for p in walls))>.002:raise ValueError('Wall gridding changed surface area')
    return output

def flatten(cells):return [p for ps in cells.values() for p in ps]

def offset(polys,distance):
    return [dict(p,v=[v+p['normal']*distance for v in p['v']]) for p in polys]
