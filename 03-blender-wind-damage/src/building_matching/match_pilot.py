"""Model -> official geometry -> national title-register, with retained uncertainty.

All identity scoring ignores height. Spatial evidence uses original model meshes.
Do not turn a nearest point or a parcel containing multiple buildings into a link.
"""
import collections,json,sys,sqlite3
from pathlib import Path
from shapely import make_valid
from shapely.geometry import shape,mapping
from shapely.ops import transform
from shapely.strtree import STRtree
from title_index import OUT,ROOT,connect,original,norm,number,road_key

BASE=OUT
lon,lat,kx,ky=129.1701,35.16046,91109.60367692978,110943.51573771262

def local(x,y,z=None):
    try:return [(v-lon)*kx for v in x],[(v-lat)*ky for v in y]
    except TypeError:return (x-lon)*kx,(y-lat)*ky

def wgs(x,y,z=None):
    try:return [v/kx+lon for v in x],[v/ky+lat for v in y]
    except TypeError:return x/kx+lon,y/ky+lat

def spatial_candidates(poly,geoms,tree):
    ranked=[]
    for i in tree.query(poly):
        other=geoms[i];inter=poly.intersection(other).area
        if inter<=0:continue
        ranked.append(dict(index=int(i),iou=inter/max(poly.area+other.area-inter,.001),
                           model_coverage=inter/max(poly.area,.001),map_coverage=inter/max(other.area,.001)))
    return sorted(ranked,key=lambda x:x['iou'],reverse=True)

def close_area(a,b):
    a,b=number(a),number(b)
    return a is not None and b is not None and a>0 and b>0 and abs(a-b)<=max(.1,.005*max(a,b))

def select_spatial_identity(ranked,links,geoms):
    """Select a register identity, grouping alternate GIS versions by register."""
    plausible=[r for r in ranked if r['iou']>=.15 or r['model_coverage']>=.5]
    result=dict(status='ambiguous' if plausible else 'unmatched',reason='no_sufficient_geometry_overlap',
                register=None,method=None,margin=None,selected=None)
    linked=[r for r in ranked if links[r['index']]['register']]
    best=linked[0] if linked else None
    if not best or best['iou']<.60:return result
    selected=links[best['index']];target=selected['register']['mgmBldrgstPk'];target_poly=geoms[best['index']];rivals=[]
    for r in ranked:
        other=links[r['index']];otherpk=other['register']['mgmBldrgstPk'] if other['register'] else None
        if otherpk==target:continue
        if otherpk is None:
            op=geoms[r['index']];inter=op.intersection(target_poly).area
            overlap=inter/max(op.area+target_poly.area-inter,.001)
            ids={c['register_pk'] for c in other['candidates'] if c['score']>=3 and not c['conflicts']}
            if overlap>=.75 and (not ids or ids=={target}):continue
        rivals.append(r['iou'])
    result['margin']=best['iou']-max(rivals,default=0);result['selected']=selected
    if result['margin']>=.15:
        result.update(status='strong_candidate',reason='unique_register_geometry_plus_identity_attributes',
                      register=selected['register'],method='original_model_projection_to_current_GIS_to_register')
    return result

def identity_candidates(db,props,parcels,roads,cities):
    pool={}
    def add(query,params):
        for row in db.execute(query,params):pool[row['line_no']]=dict(row)
    for parcel in parcels:add('SELECT * FROM titles WHERE pnu=?',(parcel,))
    for road in roads:add('SELECT * FROM titles WHERE road_key=?',(road,))
    approval=str(props.get('useapr_day') or '').strip();arch=number(props.get('archarea'))
    name=norm(props.get('bld_nm'));dong=norm(props.get('dong_nm'))
    for city in cities:
        if approval and arch and arch>0:
            tol=max(.11,arch*.0051)
            add('SELECT * FROM titles WHERE city=? AND approval=? AND arch_area BETWEEN ? AND ?', (city,approval,arch-tol,arch+tol))
        if name:add('SELECT * FROM titles WHERE city=? AND bld_name=?',(city,name))
    ranked=[]
    for r in pool.values():
        matches=[];conflicts=[];score=0;attributes=[]
        for condition,label,points in [(r['pnu'] in parcels,'parcel',1),(r['road_key'] in roads,'road_address',1),
                (bool(name) and name==r['bld_name'],'building_name',2),(bool(dong) and dong==r['dong_name'],'dong_name',4),
                (bool(approval) and approval==r['approval'],'approval_date',2),
                (close_area(props.get('archarea'),r['arch_area']),'building_area',3),
                (close_area(props.get('totalarea'),r['total_area']),'total_floor_area',3)]:
            if condition:
                matches.append(label);score+=points
                if label not in ['parcel','road_address']:attributes.append(label)
        # A nonblank disagreement in dong or name is evidence against identity.
        if dong and r['dong_name'] and dong!=r['dong_name']:conflicts.append('dong_name')
        if name and r['bld_name'] and name!=r['bld_name']:conflicts.append('building_name')
        # Building names change (e.g. a development-company description versus
        # the public brand). Dong disagreement remains a hard identity conflict.
        if 'dong_name' in conflicts:score-=8
        if 'building_name' in conflicts:score-=2
        ranked.append(dict(register_pk=r['pk'],register_line=r['line_no'],score=score,
                           matches=matches,conflicts=conflicts,attribute_match_count=len(attributes)))
    ranked.sort(key=lambda c:(-c['score'],c['register_line']))
    if not ranked:return [],'unmatched',None
    best=ranked[0];margin=best['score']-ranked[1]['score'] if len(ranked)>1 else best['score']
    address_unique=len(pool)==1 and bool({'parcel','road_address'}&set(best['matches']))
    attrs=set(best['matches'])
    address_dong_unique=('dong_name' in attrs and bool({'parcel','road_address'}&attrs)
                         and sum('dong_name' in r['matches'] and bool({'parcel','road_address'}&set(r['matches'])) for r in ranked)==1)
    rich_identity=best['score']>=8 and best['attribute_match_count']>=3 and ('building_area' in attrs or 'total_floor_area' in attrs)
    hard_conflict='dong_name' in best['conflicts']
    status='strong_candidate' if not hard_conflict and margin>=2 and (address_unique or address_dong_unique or rich_identity) else 'ambiguous'
    return ranked,status,(pool[best['register_line']] if status=='strong_candidate' else None)

def run():
    db=connect()
    fresh_base=OUT/'basic_bridge.geojson'
    fs=json.loads((fresh_base if fresh_base.exists() else BASE/'buildings.geojson').read_text(encoding='utf-8'))['features']
    base_geoms=[make_valid(transform(local,shape(f['geometry']))) for f in fs];base_tree=STRtree(base_geoms)
    bridge=json.loads((OUT/'gis_bridge.geojson').read_text(encoding='utf-8'));gis=bridge['features']
    geoms=[make_valid(transform(local,shape(f['geometry']))) for f in gis];tree=STRtree(geoms)
    links=[]
    for i,(f,poly) in enumerate(zip(gis,geoms)):
        bases=spatial_candidates(poly,base_geoms,base_tree)
        # Keep credible footprint overlaps, never parcels from nearby unrelated buildings.
        bases=[b for b in bases if b['iou']>=.5 or b['model_coverage']>=.8]
        parcels=set();roads=set();cities=set()
        for b in bases:
            p=fs[b['index']]['properties'];mg=str(p.get('bd_mgt_sn') or '')
            if len(mg)>=19 and mg[:19].isdigit():parcels.add(mg[:19]);cities.add(mg[:5])
            key=road_key(mg[:5],p.get('rd_nm'),p.get('buld_no'))
            if key:roads.add(key)
        # This bounded pilot lies inside Haeundae-gu. A national run needs a
        # verified administrative geometry layer, not this pilot fallback city.
        if not cities:cities={'26350'}
        candidates,status,selected=identity_candidates(db,f['properties'],parcels,roads,cities)
        r=original(selected) if selected else None
        links.append(dict(bridge_key=f['bridge_key'],feature_id=f.get('id'),properties=f['properties'],
                          geometry=f['geometry'],status=status,candidates=candidates[:10],
                          candidate_count=len(candidates),register=r,register_line=selected['line_no'] if selected else None,
                          base_candidates=bases[:3],parcel_keys=sorted(parcels),road_keys=sorted(roads)))
    models=json.loads((ROOT/'data/building_height_comparison/model_footprints.json').read_text(encoding='utf-8'))
    harvested=OUT/'model_metadata.sqlite3'
    if harvested.exists():
        md=sqlite3.connect(harvested.as_uri()+'?mode=ro',uri=True);md.row_factory=sqlite3.Row
        catalog=sqlite3.connect((OUT/'model_catalog.sqlite3').as_uri()+'?mode=ro',uri=True)
        b=[129.1701-700/91109.6,35.16046-700/110943.5,129.1701+700/91109.6,35.16046+700/110943.5]
        pilot_urls=[r[0] for r in catalog.execute('SELECT url FROM tiles WHERE is_leaf=1 AND east>=? AND west<=? AND north>=? AND south<=?',(b[0],b[2],b[1],b[3]))]
        catalog.close()
        known={(m['source_url'],m['batch_id']) for m in models}
        query="SELECT models.* FROM models JOIN harvest_tiles ON tile_url=url WHERE state='done' AND tile_url IN ("+','.join('?' for _ in pilot_urls)+')'
        for row in md.execute(query,pilot_urls):
            if (row['tile_url'],row['batch_id']) in known:continue
            payload=json.loads(row['metadata_json']);geometry=json.loads(row['footprint_wgs84'])
            models.append(dict(model_key=row['model_key'],source_url=row['tile_url'],source_kind='lod4_harvest',
                               batch_id=row['batch_id'],attributes=payload['attributes'],
                               footprint=mapping(make_valid(transform(local,shape(geometry))))))
        md.close()
    previous={m['model_key']:m for m in json.loads((ROOT/'data/building_height_comparison/model_comparisons.json').read_text(encoding='utf-8'))}
    results=[]
    for m in models:
        poly=make_valid(shape(m['footprint']));ranked=spatial_candidates(poly,geoms,tree)
        plausible=[r for r in ranked if r['iou']>=.15 or r['model_coverage']>=.5]
        selection=select_spatial_identity(ranked,links,geoms)
        status,reason,register,method,margin=(selection[k] for k in ['status','reason','register','method','margin'])
        old=previous.get(m['model_key'],dict(identity_quality='not_previously_processed',register=None))
        # Previously reviewed geometry anchors are retained; report disagreements.
        if old['identity_quality']=='reviewed_LCT_anchor':
            if register and register['mgmBldrgstPk']!=old['register']['mgmBldrgstPk']:
                status='conflict';reason='new_bridge_disagrees_with_reviewed_anchor';register=None
            else:
                register=old['register'];status='reviewed_anchor';reason='existing_reviewed_LCT_identity_anchor';method='reviewed_anchor'
        # Preserve old single-building footprint/address candidates if new GIS is
        # missing; don't promote them to reviewed or let two methods disagree.
        elif old['register']:
            oldpk=old['register']['mgmBldrgstPk']
            if register and register['mgmBldrgstPk']!=oldpk:
                status='conflict';reason='old_and_new_geometry_bridges_disagree';register=None
            elif register is None and status!='conflict':
                register=old['register'];status='strong_candidate';reason='existing_unique_basic_footprint_and_address_candidate';method='existing_basic_footprint_plus_address'
        # Use the national original row for every selected title, including
        # retained reviewed anchors and candidates from the earlier pilot.
        if register:
            rows=db.execute('SELECT * FROM titles WHERE pk=?',(register['mgmBldrgstPk'],)).fetchall()
            if len(rows)!=1:raise RuntimeError('Selected register PK is not unique')
            register=original(rows[0])
        candidates=[]
        for r in plausible[:6]:
            link=links[r['index']]
            candidates.append(dict(**r,bridge_key=link['bridge_key'],feature_id=link['feature_id'],
                                   gis_register_status=link['status'],register_candidates=link['candidates'][:4]))
        source_pnu=m['attributes'].get('PNU_NO');matched_pnu=None
        parcel_candidates=[dict(r) for r in db.execute('SELECT pk,dong_name,line_no FROM titles WHERE pnu=?',(source_pnu,))] if source_pnu else []
        if not register and parcel_candidates:
            status='ambiguous';reason='source_parcel_candidates_without_unique_building_geometry'
        if register:
            rows=db.execute('SELECT pnu FROM titles WHERE pk=?',(register['mgmBldrgstPk'],)).fetchall()
            matched_pnu=rows[0]['pnu'] if len(rows)==1 else None
        results.append(dict(model_key=m['model_key'],source_url=m['source_url'],source_kind=m['source_kind'],batch_id=m['batch_id'],
                            source_model_attributes=m['attributes'],footprint_local=m['footprint'],
                            footprint_wgs84=mapping(transform(wgs,poly)),geometry_candidates=candidates,
                            status=status,reason=reason,method=method,register=register,
                            registry_pk=register['mgmBldrgstPk'] if register else None,
                            source_pnu=source_pnu,matched_register_pnu=matched_pnu,
                            source_parcel_candidates=parcel_candidates,spatial_identity_margin=margin,
                            parcel_disagreement=bool(source_pnu and matched_pnu and source_pnu!=matched_pnu),
                            source_parcel_is_identity_proof=False,height_used_for_identity=False))
    pkmodels=collections.defaultdict(list)
    for r in results:
        if r['registry_pk']:pkmodels[r['registry_pk']].append(r['model_key'])
    for r in results:r['same_register_model_records']=pkmodels.get(r['registry_pk'],[])
    summary=dict(scope='Cached original models plus harvested Elcity leaf tiles; not nationwide model matching',
        model_records=len(results),status_counts=dict(collections.Counter(r['status'] for r in results)),
        linked_model_records=sum(r['registry_pk'] is not None for r in results),
        distinct_linked_register_pks=len(pkmodels),reviewed_model_records=sum(r['status']=='reviewed_anchor' for r in results),
        gis_features=len(links),gis_register_status_counts=dict(collections.Counter(r['status'] for r in links)),
        repeated_register_groups=sum(len(v)>1 for v in pkmodels.values()),
        national_title_index_rows=db.execute('SELECT count(*) FROM titles').fetchone()[0],
        national_matching_complete=False,automatic_matches_are_candidates=True,
        height_used_for_identity=False,live_texture_collector_untouched=True,
        partial_model_and_repeated_LOD_not_counted_as_unique_physical_buildings=True)
    for name,obj in [('gis_register_links.json',links),('model_register_links.json',results),('summary.json',summary)]:
        (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
    db.close();print('MATCH_PILOT_COMPLETE',json.dumps(summary,ensure_ascii=False),flush=True)

if __name__=='__main__':run()
