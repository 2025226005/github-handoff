"""Whole pre-damage building silhouettes; shared pure constants also used in Blender."""
SCHEMA='building_grade_v2'
GRADE_IDS={'minor':1,'major':2,'destroyed':3}
UNDAMAGED_ID=4
PALETTE=[[0,0,0],[255,255,0],[255,165,0],[255,0,0],[255,255,255]]
LEGACY_PALETTE=[[0,0,0],[255,255,0],[255,0,0],[255,0,255]]
SEMANTICS='Visible pre-damage building silhouette at the shared camera; surviving and removed portions are one building grade. Undamaged buildings are white (ID 4), terrain/background black (ID 0). Other buildings and terrain occlude hidden surfaces. Debris outside the building is excluded.'


def package_masks(out,scene):
    from pathlib import Path
    import numpy as np
    from PIL import Image
    from runtime import write_json
    out=Path(out);colors=scene['whole_building_mask'].get('palette',LEGACY_PALETTE)
    palette=np.array(colors,dtype=np.uint8);counts={};checks={};healthy=scene['whole_building_mask'].get('undamaged_building_id',0)
    allowed={0,healthy}|{GRADE_IDS[d['grade']] for d in scene['damage'] if d['applied']}
    for view in scene['views']:
        raw=np.array(Image.open(out/f'building_mask_raw_{view}.png').convert('RGB'),dtype=np.int32)
        ids=np.zeros(raw.shape[:2],dtype=np.uint8)
        for row in range(0,len(raw),96):
            delta=raw[row:row+96,:,None,:]-palette[None,None,:,:].astype(np.int32);ids[row:row+96]=(delta*delta).sum(3).argmin(2)
        after=np.array(Image.open(out/f'after_{view}.png').convert('RGB'));selected=np.isin(ids,list(GRADE_IDS.values()))
        foreground=ids>0;overlay=after.copy();overlay[foreground]=(.4*after[foreground]+.6*palette[ids[foreground]]).astype('uint8')
        for prefix,array in [('building_damage_mask_ids',ids),('building_damage_mask_color',palette[ids]),
                             ('building_damage_mask_binary',selected.astype('uint8')*255),('building_damage_overlay',overlay)]:
            Image.fromarray(array).save(out/f'{prefix}_{view}.png')
        checks[view+'_aligned']=raw.shape==after.shape
        checks[view+'_valid_grade_ids']=set(np.unique(ids)).issubset(allowed)
        checks[view+'_damage_presence_matches_scene']=bool(np.any(selected)) if scene['applied_damage_buildings'] else not np.any(selected)
        counts[view]={str(i):int((ids==i).sum()) for i in range(len(colors))}
    evidence=scene['whole_building_mask']
    checks['all_model_buildings_in_mask']=evidence['building_count']==scene['buildings']
    checks['damaged_buildings_labelled']=evidence['labelled_buildings']==scene['applied_damage_buildings']
    checks['pre_damage_geometry_preserved']=evidence['source_meshes_equal_before']
    labels={'0':'background' if healthy else 'background_or_undamaged',**{str(v):k for k,v in GRADE_IDS.items()}}
    if healthy:labels[str(healthy)]='undamaged'
    result=dict(passed=all(checks.values()),schema=SCHEMA if healthy else 'building_grade_v1',checks=checks,pixels=counts,ids=labels,palette=colors,semantics=SEMANTICS if healthy else 'Legacy whole building grade mask; undamaged and background share ID 0.')
    write_json(out/'building_mask_definition.json',result)
    if not result['passed']:raise RuntimeError('Whole-building grade mask verification failed')
    return result
