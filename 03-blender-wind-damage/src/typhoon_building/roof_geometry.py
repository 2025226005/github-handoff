"""UV-preserving source polygon clipping, shared by single-building and district pilots."""


def clip(poly, axis, value, greater):
    result=[]
    for i,a in enumerate(poly):
        b=poly[(i+1)%len(poly)]
        ina=a[0][axis]>=value if greater else a[0][axis]<=value
        inb=b[0][axis]>=value if greater else b[0][axis]<=value
        if ina:
            result.append(a)
        if ina!=inb:
            t=(value-a[0][axis])/(b[0][axis]-a[0][axis])
            result.append((a[0].lerp(b[0],t),a[1].lerp(b[1],t)))
    return result


def area(poly):
    vs=poly['v']
    return sum((vs[i]-vs[0]).cross(vs[i+1]-vs[0]).length/2 for i in range(1,len(vs)-1))


def split_roof(roof,width=.72,length=1.9):
    import math
    vs=[v for p in roof for v in p['v']]
    if not vs:
        raise ValueError('No roof polygons')
    xr=range(math.floor(min(v.x for v in vs)/width),math.ceil(max(v.x for v in vs)/width))
    yr=range(math.floor(min(v.y for v in vs)/length),math.ceil(max(v.y for v in vs)/length))
    cells={}
    for p in roof:
        for ix in xr:
            for iy in yr:
                poly=list(zip(p['v'],p['uv']))
                for axis,value,greater in [(0,ix*width,True),(0,(ix+1)*width,False),(1,iy*length,True),(1,(iy+1)*length,False)]:
                    if len(poly)>=3:
                        poly=clip(poly,axis,value,greater)
                if len(poly)>=3:
                    piece=dict(p,v=[x[0] for x in poly],uv=[x[1] for x in poly],original_face=p['index'])
                    if area(piece)>.00001:
                        cells.setdefault((ix,iy),[]).append(piece)
    original_area=sum(area(p) for p in roof)
    split_area=sum(area(p) for ps in cells.values() for p in ps)
    if abs(original_area-split_area)>max(.002,original_area*1e-5):
        raise ValueError(f'Clipping changed roof area: {original_area} -> {split_area}')
    return cells
