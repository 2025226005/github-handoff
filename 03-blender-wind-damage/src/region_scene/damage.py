"""Apply the validated surface-area presets to eligible low-rise region objects."""
import math,random
from mathutils import Vector,Euler,Quaternion
from mathutils.bvhtree import BVHTree
from blender_geometry import meshob,polygons,flat_material
from roof_geometry import area,clip,split_roof
from preset_surface_geometry import take_area,cell_area,flatten,offset,wall_grid,centre
from damage_type_geometry import fold_panels,beam_polys
from damage_detail import rough_material,roof_system,RoofFrame,structure,low_remnants
from damage_profiles import CLADDING_PROFILES, PARTIAL_ROOF_CLADDING_PROFILES, RESCUENET_PROFILE, validate_profile


def selected_facade(cells, view):
    planes = {}
    for key, parts in cells.items():
        planes.setdefault(key[0], {})[key] = parts
    areas = {plane: cell_area(parts) for plane,parts in planes.items()}
    largest = max(areas.values())
    usable = [plane for plane,area_m2 in areas.items() if area_m2 >= largest/2]
    selected = max(usable, key=lambda plane: (
        next(iter(planes[plane].values()))[0]['normal'].dot(view), areas[plane]))
    return planes[selected], areas[selected]

def apply(ob,record,grade,col,reference,seed,profile=None,ground_at=None,debris_ground=None):
    if profile is not None:
        validate_profile(profile)
    rng=random.Random(seed);ps=polygons(ob);roof=[p for p in ps if p['normal_z']>.6];walls=[p for p in ps if abs(p['normal_z'])<=.6]
    if not roof or not walls:return dict(applied=False,reason='source has no identifiable roof/wall surface')
    height=max(v.z for p in ps for v in p['v'])-min(v.z for p in ps for v in p['v'])
    if height>15:return dict(applied=False,reason='low-rise prototype guard: height exceeds 15m')
    projection=[[[float(v.x),float(v.y)] for v in p['v']] for p in roof]
    # Do clipping and fine geometry near zero, then rigidly translate objects.
    # This avoids loss of precision in large ENU regions.
    origin=Vector((sum(v.x for p in roof for v in p['v'])/sum(len(p['v']) for p in roof),sum(v.y for p in roof for v in p['v'])/sum(len(p['v']) for p in roof),min(v.z for p in ps for v in p['v'])))
    ps=[dict(p,v=[v-origin for v in p['v']]) for p in ps];roof=[p for p in ps if p['normal_z']>.6];walls=[p for p in ps if abs(p['normal_z'])<=.6]
    ident=record['building_id'];prefix='D_'+ident[-10:];mats=list(ob.data.materials);ground=0.;roof_area=sum(area(p) for p in roof);wall_area=sum(area(p) for p in walls)
    system=roof_system(record['properties']);frame=RoofFrame(roof)
    substrate=rough_material(prefix+'_assumed_roof_substrate',(.43,.44,.41) if system=='concrete_slab' else (.47,.36,.23))
    backing=rough_material(prefix+'_assumed_wall_backing',(.42,.39,.30));inside=rough_material(prefix+'_assumed_floor',(.28,.29,.28));steel=flat_material(prefix+'_assumed_members',(.22,.25,.25),.45)
    wood=rough_material(prefix+'_assumed_wood_fragments',(.36,.25,.14));underside=flat_material(prefix+'_panel_underside',(.45,.48,.48),.35)
    targets={'minor':{'DS01':15,'DS02':5,'DS03':0,'DS04':0,'DS07':8},'major':{'DS01':20,'DS02':10,'DS03':40,'DS04':20,'DS07':10},'destroyed':{'DS01':0,'DS02':0,'DS03':0,'DS04':0,'DS07':0}}[grade].copy()
    if profile is not None:targets=profile['area_pct'].copy()
    fold_allowed=system=='metal_sheet'
    if not fold_allowed:targets['DS02']=0
    cladding_profile = profile is not None and profile.get('criteria') in CLADDING_PROFILES
    rescuenet_profile = profile is not None and profile.get('criteria') == RESCUENET_PROFILE
    legacy_collapse = grade == 'destroyed' and not rescuenet_profile
    sampled_collapse = grade == 'destroyed' and profile is not None and profile.get('criteria') in PARTIAL_ROOF_CLADDING_PROFILES
    full_roof_loss = targets['DS03'] == 100
    wall_face_damage = None
    retained_roof_area = 0.
    collapse_variant = None
    created=[];templates=[];actual={k:0 for k in targets};proxies=[];struct_counts={'roof_member_segments':0,'columns':0};wall_fragments=0
    def put(name,parts,materials,code=0,role='damage',assumed=False):
        if assumed:parts=[dict(p,mat=0) for p in parts]
        result=meshob(prefix+'_'+name,parts,materials,col,code,role,ident)
        if result:result.location=origin;created.append(result)
        return result
    def removed(name,parts,code):
        result=meshob(prefix+'_'+name,parts,mats,reference,code,'annotation_only',ident)
        if result:result.location=origin;proxies.append(result)
        return result
    floor=[dict(v=[Vector((v.x,v.y,ground+.035)) for v in p['v']],mat=0) for p in roof]
    put('inferred_floor',floor,[inside],5 if legacy_collapse else 0,'inferred',True)
    if legacy_collapse:
        retain_pct = (profile or {}).get('collapsed_roof_retained_pct', 0.)
        roof_loss_reference = roof
        collapse_variant = 'roof_remnant' if retain_pct else 'upper_structure_loss'
        if targets['DS04'] == 100:
            lost = walls
            actual['DS04'] = wall_area
        else:
            low=[];lost=[]
            for p in walls:
                q=clip(list(zip(p['v'],p['uv'])),2,ground+.65,False)
                if len(q)>=3:low.append(dict(p,v=[v for v,u in q],uv=[u for v,u in q]))
                q=clip(list(zip(p['v'],p['uv'])),2,ground+.65,True)
                if len(q)>=3:lost.append(dict(p,v=[v for v,u in q],uv=[u for v,u in q]))
            put('low_source_remnants',low,mats,5,'source_remnants')
        if retain_pct:
            cells = frame.cells(roof,system)
            retained, scattered = take_area(
                cells, roof_area * retain_pct / 100,
                frame.damage_score('DS01',profile['roof_offsets']['DS01'],profile['layout_angle_rad'],seed))
            retained_roof_area = cell_area(retained)
            panels = flatten(retained)
            if sampled_collapse:
                if not panels or retained_roof_area <= 0:
                    raise ValueError('Partial roof collapse must leave some source roof area')
                actual['DS03'] = cell_area(scattered)
                roof_loss_reference = flatten(scattered)
            pivot = centre(panels)
            tilt = Quaternion(frame.v, .15)
            moved = [dict(p, v=[pivot + tilt @ (v - pivot) for v in p['v']]) for p in panels]
            shift = ground + .34 - min(v.z for p in moved for v in p['v'])
            remnant = put('collapsed_roof_remnant',moved,mats,5,'source_roof_remnant')
            remnant.location.z += shift
            solid = remnant.modifiers.new('Collapsed_roof_thickness','SOLIDIFY')
            solid.thickness = .12 if system == 'concrete_slab' else .025
            templates = list(scattered.values())
        else:
            templates = list(split_roof(roof,.8,.8).values())
        for parts in wall_grid(lost,.65).values():
            if sum(area(p) for p in parts)>.12:templates.append(parts);wall_fragments+=1
        put('low_member_remnants',low_remnants(frame,seed,system),[inside if system=='concrete_slab' else steel],5,'inferred_low_members',True)
        # A collapsed source roof is a removal annotation just as DS03 is.
        # It must remain locatable even when the low floor is hidden by terrain.
        removed('collapsed_roof_loss_reference',roof_loss_reference,5)
        removed('collapsed_wall_loss_reference',lost,5)
    else:
        r={} if full_roof_loss else frame.cells(roof,system)
        w={} if targets['DS04'] == 100 else wall_grid(walls,.55)
        c=centre(roof);selected={}
        for ds in ['DS03','DS01','DS02']:
            offset_xy=(profile['roof_offsets'][ds] if profile else {'DS03':[.05,-.12],'DS01':[-.2,.2],'DS02':[.25,.15]}[ds])
            angle=profile['layout_angle_rad'] if profile else .55
            if full_roof_loss and ds == 'DS03':
                chosen,r=r,{}
            else:
                chosen,r=take_area(r,roof_area*targets[ds]/100,frame.damage_score(ds,offset_xy,angle,seed))
            selected[ds]=chosen;actual[ds]=cell_area(chosen)
        if full_roof_loss:
            actual['DS03']=roof_area
        retained = flatten(r)
        if rescuenet_profile and grade == 'destroyed' and retained:
            shift = ground + .34 - min(v.z for p in retained for v in p['v'])
            retained = [dict(p, v=[v + Vector((0, 0, shift)) for v in p['v']]) for p in retained]
        remaining=put('roof_remaining',retained,mats,role='source_remaining')
        if remaining:
            mod=remaining.modifiers.new('Assumed_roof_layer_thickness','SOLIDIFY');mod.thickness=.12 if system=='concrete_slab' else .012;mod.offset=-1
        if not full_roof_loss and not (rescuenet_profile and grade == 'destroyed'):
            put('other_source_faces',[p for p in ps if p['normal_z']<-.6],mats,role='source_remaining')
        put('substrate',offset(flatten(selected['DS01']),-.035),[substrate],1,'assumed_substrate',True)
        put('under_fold',offset(flatten(selected['DS02']),-.04),[substrate],0,'assumed_substrate',True)
        if selected['DS02']:
            angle=profile['layout_angle_rad'] if profile else math.atan2(.53,.85)
            parts=fold_panels(flatten(selected['DS02']),frame.u*math.cos(angle)+frame.v*math.sin(angle),.10)
            folded=put('folded',parts,mats+[underside],2,'deformed_source')
            mod=folded.modifiers.new('Lifted_sheet_thickness','SOLIDIFY');mod.thickness=.012;mod.material_offset=len(mats)
        if full_roof_loss or selected['DS03']:
            removed('roof_loss_reference',roof if full_roof_loss else flatten(selected['DS03']),3)
        if selected['DS03'] and not rescuenet_profile:
            parts,columns,struct_counts=structure(frame,system)
            put('cross_roof_members',parts,[steel if system!='tile_or_slate' else wood],0,'inferred',True)
            put('source_sized_columns',columns,[inside if system=='concrete_slab' else steel],0,'inferred',True)
        angle=profile['layout_angle_rad'] if profile else math.atan2(-.8,.6)
        view=Vector((math.cos(angle),math.sin(angle),0))
        def wall_score(point, key):
            return -w[key][0]['normal'].dot(view)*30+(point.z-ground-height*.5)**2+.05*((point.x-c.x)**2+(point.y-c.y)**2)
        if cladding_profile:
            face, face_area = selected_facade(w, view)
            face_pct = targets['DS07']
            requested_area = face_area * face_pct/100
            chosen, remaining = take_area(face,requested_area,wall_score)
            w = {key: parts for key,parts in w.items() if key not in face} | remaining
            selected.update(DS04={}, DS07=chosen)
            actual['DS07'] = cell_area(chosen)
            targets['DS07'] = 100 * requested_area/wall_area
            wall_face_damage = dict(area_m2=face_area, target_pct=face_pct, realized_pct=100*actual['DS07']/face_area)
        else:
            for ds in ['DS04','DS07']:
                if ds == 'DS04' and targets[ds] == 100:
                    selected[ds]={0:walls};actual[ds]=wall_area
                else:
                    chosen,w=take_area(w,wall_area*targets[ds]/100,wall_score)
                    selected[ds]=chosen;actual[ds]=cell_area(chosen)
        put('wall_remaining',flatten(w),mats,role='source_remaining')
        put('wall_backing',offset(flatten(selected['DS07']),-.04),[backing],7,'assumed_wall_substrate',True)
        if selected['DS04']:removed('wall_loss_reference',flatten(selected['DS04']),4)
        if not rescuenet_profile:
            for ds in ['DS01','DS03','DS04','DS07']:templates+=list(selected[ds].values())
    # Remove only the after-scene copy; the before object and source mesh survive.
    import bpy
    bpy.data.objects.remove(ob,do_unlink=True)
    count={'minor':12,'major':66,'destroyed':128}[grade]
    if profile is not None:count=0 if rescuenet_profile else profile['debris_count']
    allvs=[v for p in roof for v in p['v']];x0,x1=min(v.x for v in allvs),max(v.x for v in allvs);y0,y1=min(v.y for v in allvs),max(v.y for v in allvs)
    for i in range(count):
        source_fragment=bool(templates and i%3!=2)
        if source_fragment:parts=rng.choice(templates);materials=mats
        else:
            length=rng.uniform(.35,1.8);parts=beam_polys(Vector((-length/2,0,0)),Vector((length/2,0,0)),rng.uniform(.05,.12));materials=[wood if i%2 else steel]
        center=centre(parts);rot=Euler((rng.uniform(-.2,.2),rng.uniform(-.2,.2),rng.uniform(0,math.tau))).to_matrix()
        if grade=='destroyed' and i%2==0:
            for _ in range(80):
                lx,ly=rng.uniform(frame.x0,frame.x1),rng.uniform(frame.y0,frame.y1);hit=frame.hit(lx,ly)
                if hit is not None:x,y=hit.x,hit.y;break
            else:x,y=rng.uniform(x0,x1),rng.uniform(y0,y1)
            pile=rng.uniform(.03,.32)
        else:
            angle=profile['layout_angle_rad'] if profile else -.35;du,dv=math.cos(angle),math.sin(angle);ex=(x1-x0)/2;ey=(y1-y0)/2
            distance=ex*abs(du)+ey*abs(dv)+rng.uniform(.3,3.8);side=rng.uniform(-ey*abs(du)-ex*abs(dv),ey*abs(du)+ex*abs(dv))
            x=(x0+x1)/2+du*distance-dv*side;y=(y0+y1)/2+dv*distance+du*side;pile=rng.uniform(.015,.10)
        q=[dict(p,v=[rot@(v-center) for v in p['v']],mat=p.get('mat',0) if materials==mats else 0) for p in parts]
        low=min(v.z for p in q for v in p['v']);z=ground
        if ground_at:
            sample=ground_at(x+origin.x,y+origin.y)
            if sample is not None:z=sample-origin.z
        q=[dict(p,v=[v+Vector((x,y,z+pile-low)) for v in p['v']]) for p in q]
        debris=put('debris_'+str(i),q,materials,6,'debris')
        if source_fragment:
            mod=debris.modifiers.new('Panel_fragment_thickness','SOLIDIFY');mod.thickness=.012
    debris_measurement = {}
    if rescuenet_profile:
        bounds = (x0 + origin.x, y0 + origin.y, x1 + origin.x, y1 + origin.y)
        footprint = (record.get('building_dimensions') or {}).get('footprint_area_m2')
        if not footprint or footprint <= 0:
            footprint = sum(area(p) * p['normal_z'] for p in roof)
        if debris_ground is None:
            raise ValueError('RescueNet debris requires shared scene ground placement')
        target = footprint * profile['debris_area_pct'] / 100
        fragment_sources = [part for ds in ('DS01','DS03','DS04','DS07') for part in flatten(selected[ds])]
        if full_roof_loss:
            fragment_sources.extend(roof)
        parts, realized = debris_ground.fragments(bounds, footprint, target, origin, profile['layout_angle_rad'],
                                                 rng, ground_at, fragment_sources)
        debris = put('measured_debris',parts,[wood,steel,substrate,*mats],6,'debris')
        if debris:
            debris.modifiers.new('Debris_thickness','SOLIDIFY').thickness = .035
        count = len(parts)
        debris_measurement = dict(debris_layout='scattered_source_fragments_v1',
                                  debris_footprint_m2=footprint, debris_target_m2=target, debris_realized_m2=realized,
                                  debris_target_pct=profile['debris_area_pct'], debris_realized_pct=100*realized/footprint)
    pct={ds:100*actual[ds]/(roof_area if ds in ['DS01','DS02','DS03'] else wall_area) for ds in actual}
    return dict(applied=True,grade=grade,building_id=ident,source_roof_area_m2=roof_area,source_wall_area_m2=wall_area,
                target_pct=targets,realized_source_area_pct=pct,DS05_collapse_footprint_pct=100 if legacy_collapse else 0,
                DS06_debris_objects=count,fold_material_gate=fold_allowed,geometry_objects=len(created),random_profile=profile,
                engine_version='damage_'+profile['criteria'] if cladding_profile or rescuenet_profile else 'damage_detail_v2',
                wall_face_damage=wall_face_damage,
                source_roof_removal_pct=100*(1-retained_roof_area/roof_area) if legacy_collapse else pct['DS03'],
                collapsed_roof_retained_pct=100*retained_roof_area/roof_area if legacy_collapse else None,
                collapse_variant=collapse_variant,
                roof_system=system,structure_details=struct_counts,wall_debris_template_cells=wall_fragments,
                roof_projection_xy_m=projection,mask_removal_reference_DS05=legacy_collapse,
                note='Static low-rise appearance preset; inferred layers/members; not structural wind simulation',
                **debris_measurement)
