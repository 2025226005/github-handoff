"""Resumable Korean synthetic wind-damage dataset; 300 pairs by default."""
import argparse,collections,errno,hashlib,html,json,math,os,secrets,shutil,sys
from contextlib import contextmanager,nullcontext,redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from runtime import ROOT,CACHE,VERSION,read_json,write_json,scale,source_snapshot,new_run_folder,make_result_folders,result_json_dir
import numpy as np
from PIL import Image
from shapely.geometry import Point, shape, box
from shapely.prepared import prep
from shapely.strtree import STRtree
from sample_korea import KoreanLand,WaterScreen,passes_water,fraction_report
from damage_profiles import (DAMAGE_CRITERIA, RESCUENET_PROFILE, INDEPENDENT_DAMAGE_LAYOUT, LEGACY_SPATIAL_DAMAGE_LAYOUT,
                             SPATIAL_DAMAGE_LAYOUT, THRESHOLD_SPATIAL_DAMAGE_LAYOUT, make_plan, damage_count,
                             input_damage_percent, selection_report)
from severity_masks import SCHEMA as MASK_SCHEMA,PALETTE as GRADE_PALETTE,SEMANTICS as GRADE_SEMANTICS
from combined_masks import SCHEMA as COMBINED_SCHEMA, MASK as COMBINED_IDS, COLOR as COMBINED_COLOR
from combined_masks import IDS as COMBINED_LABELS, PALETTE as COMBINED_PALETTE, DEFINITION as COMBINED_DEFINITION
from combined_masks import OBJECT_CLASSES, definition as combined_definition
from flight_camera import HORIZONTAL_FOV_DEG, camera_under_building, ground_width, validate_flight_height
from regional_sampling import GRID_GAP_M, REGION_FLIGHT_HEIGHT_M, REGION_TERRAIN_SIZE_M, capture_grid, region_boundary
from prepare_region import prepare
from generate_region import generate_region
from dataset_registry import Registry,bounds,overlaps,image_hash
from dataset_storage import local_cache,cleanup,prune_source_cache

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'street_scene'))
from coordinate_street_sources import (PARKING_ARCHIVE_PATTERN, TRAFFIC_SIGNAL_CACHE,
                                       collect_parking_features, collect_signal_features, facility_key_issue, show_facility_status)
from map3d_sources import MapSourceError,VWorldKeyError,show_vworld_key_status
from gis_client import GisFailure
from prepare_dataset_streets import STREET_SCHEMA, dataset_streets
from road_boundary_index import RoadBoundaryIndex, road_archives, road_snapshot

STORAGE_ERRORS={getattr(errno,name) for name in ('ENOSPC','EDQUOT','EROFS') if hasattr(errno,name)}

def child_seed(seed,attempt,purpose):
    return int(hashlib.sha256(f'{seed}/{attempt}/{purpose}'.encode()).hexdigest()[:15],16)


class BatchBusyError(RuntimeError):
    pass


@contextmanager
def batch_lock(folder):
    """OS-owned lock is released even after a crash; no stale PID guessing."""
    file=(Path(folder)/'.batch.lock').open('a+b')
    try:
        file.seek(0,2)
        if file.tell()==0:file.write(b'0');file.flush()
        file.seek(0)
        if os.name=='nt':
            import msvcrt
            try:msvcrt.locking(file.fileno(),msvcrt.LK_NBLCK,1)
            except OSError:raise BatchBusyError('This dataset is already being generated in another process') from None
        else:
            import fcntl
            try:fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:raise BatchBusyError('This dataset is already being generated in another process') from None
        yield
    finally:file.close()

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def copy_atomic(source,destination):
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    temporary=destination.with_name(destination.name+'.part');shutil.copyfile(source,temporary);temporary.replace(destination)


def record_scene_error(out, entry, stage, error):
    failures=entry.setdefault('scene_errors',[])
    detail=dict(stage=stage,type=type(error).__name__,message=str(error)[:600])
    failures.append(detail)
    folder=out/'errors'
    name=f'attempt_{entry["attempt"]:05d}_try_{len(failures)}'
    write_json(result_json_dir(out)/'errors'/(name+'.json'),dict(longitude=entry['longitude'],latitude=entry['latitude'],**detail))
    if entry['runs']:
        run=(out/entry['runs'][-1]).resolve()
        if not run.is_relative_to(out/'_scenes'):
            raise ValueError('Invalid failure log path')
        log=run/'blender.log'
        if log.is_file():
            folder.mkdir(exist_ok=True)
            with log.open('rb') as source:
                source.seek(max(0,log.stat().st_size-16384))
                (folder/(name+'.blender.log')).write_bytes(source.read())
    return len(failures)


def publish_pair(staged, out, pair):
    for relative in [*pair['files'].values(), pair['metadata']]:
        dest=out/relative
        dest.parent.mkdir(exist_ok=True,parents=True)
        (staged/relative).replace(dest)


def compact_attempt(entry):
    for field in ('damage_plan','water_screen','parking_features','parking_query','signal_features','signal_query','damage_seed','distance_agreement'):
        entry.pop(field,None)


def reject_candidate(out, state, registry, entry, reason):
    entry['status']='rejected_'+reason
    if state['config'].get('continue_on_scene_error'):
        compact_attempt(entry)
    registry.release(out,entry['attempt'])
    write_json(result_json_dir(out)/'progress.json',state)
    cleanup(out,entry)

def eligible_buildings(prepared,size,original_only=False):
    roi=box(-size/2,-size/2,size/2,size/2).buffer(-8);result={}
    for b in prepared['buildings']:
        if original_only and b.get('geometry_kind')!='vworld_original':continue
        if b.get('above_ground_model_excluded'):continue
        height=b.get('model_vertical_extent_m',b['estimated_height_m'])
        poly=shape(b['footprint'])
        # Only include footprints that fit inside the camera margin.
        if 0<height<=15 and roi.contains(poly) and poly.area>=25:
            center=poly.centroid
            result[b['building_id']]=(center.x,center.y)
    return result

def separated(lon,lat,accepted,size):
    return all(not overlaps(bounds(lon,lat,size),bounds(r['longitude'],r['latitude'],r.get('coverage_size_m',r.get('size_m',size)))) for r in accepted)

def export_pair(out,entry,run,water,labels,number,*,structured=False):
    ident=f'{number:04d}';scene=read_json(run/'scene_measurements.json');verify=read_json(run/'verification.json')
    if not verify['passed']:raise RuntimeError('Region verification failed')
    quality=read_json(run/'quality_verification.json') if (run/'quality_verification.json').exists() else None
    if quality and not quality['passed']:return None
    before=np.array(Image.open(run/'before_ortho.png').convert('RGB'));after=np.array(Image.open(run/'after_ortho.png').convert('RGB'))
    mask=np.array(Image.open(run/'damage_mask_ids_ortho.png'))
    whole=bool(scene.get('whole_building_mask'));selection=None;has_damage=bool(entry['damage_plan'])
    street=scene.get('street_damage')
    if entry.get('street_schema')==STREET_SCHEMA and not street:
        raise RuntimeError('Missing street damage records')
    if entry.get('mask_schema')==MASK_SCHEMA:
        if not whole:raise RuntimeError('Missing whole-building grade mask')
        if scene['whole_building_mask'].get('undamaged_building_id')!=4:raise RuntimeError('Missing separate undamaged-building mask class')
        selection=selection_report(entry['eligible_buildings'],entry['damage_percent'],entry['damage_plan'],scene['damage'])
        if not selection['passed']:return None
    if has_damage and (not scene['applied_damage_buildings'] or not np.any(mask)):return None
    if before.shape!=after.shape or before.shape[:2]!=mask.shape or bool(np.any(before!=after))!=bool(has_damage or street):raise RuntimeError('Unaligned images or RGB change inconsistent with selected damage')
    files={}
    mask_prefix='building_damage' if whole else 'damage'
    exports=[('before','before_ortho.png','before'),('after','after_ortho.png','after'),
        ('mask_ids',mask_prefix+'_mask_ids_ortho.png','masks/ids'),('mask_binary',mask_prefix+'_mask_binary_ortho.png','masks/binary'),
        ('overlay',mask_prefix+'_overlay_ortho.png','overlays')]
    if whole:exports+=[('mask_color','building_damage_mask_color_ortho.png','masks/color'),
        ('damage_type_ids','damage_mask_ids_ortho.png','damage_types/ids'),('damage_type_binary','damage_mask_binary_ortho.png','damage_types/binary')]
    combined=entry.get('combined_mask_schema')==COMBINED_SCHEMA
    if combined:
        combined_info=read_json(run/COMBINED_DEFINITION)
        if combined_info['schema']!=COMBINED_SCHEMA:
            raise RuntimeError('Unexpected combined mask schema')
        if 'admin_region' not in entry and not all(combined_info['object_pixels'][role]>0 for role in OBJECT_CLASSES):
            return None
        exports.extend([('combined_mask_ids',COMBINED_IDS,'masks/combined'),
                        ('combined_mask_color',COMBINED_COLOR,'masks/combined_color')])
    if street:
        from run_street_damage_examples import threshold_mask
        street_mask=threshold_mask(run/'street_damage_mask_raw_ortho.png')
        if street_mask.size!=(before.shape[1],before.shape[0]):raise RuntimeError('Street mask alignment mismatch')
        if street_mask.getextrema()!=(0,255):return None
        street['visible_pixels']=street_mask.histogram()[255]
        street_mask.save(run/street['orthophoto_mask'])
        exports.append(('street_mask_binary',street['orthophoto_mask'],'masks/street_binary'))
    if structured:
        subfolders = {'before':'images/before','after':'images/after','overlays':'images/overlays',
                      'damage_types/ids':'masks/damage_types/ids','damage_types/binary':'masks/damage_types/binary'}
        exports = [(key, source, subfolders.get(subdir, subdir)) for key, source, subdir in exports]
    land_folder = 'masks/landcover' if structured else 'landcover'
    water_folder = 'masks/water' if structured else 'water_masks'
    metadata_folder = 'json/pairs' if structured else 'metadata'
    for key,source,subdir in exports:
        dest=out/subdir/(ident+'.png');copy_atomic(run/source,dest);files[key]=dest.relative_to(out).as_posix()
    land=out/land_folder/f'{ident}.png';copy_atomic(water['label_image'],land);files['landcover']=land.relative_to(out).as_posix()
    flight_height=entry.get('flight_height_m')
    if flight_height is None:
        (out/water_folder).mkdir(parents=True,exist_ok=True)
        water_mask=Image.fromarray((labels==80).astype('uint8')*255).resize((mask.shape[1],mask.shape[0]),Image.Resampling.NEAREST)
        water_mask.save(out/water_folder/f'{ident}.png');files['water_mask']=f'{water_folder}/{ident}.png'
    records=read_json(run/'building_records.json');water=dict(water,label_image=files['landcover'])
    metadata=dict(id=ident,attempt=entry['attempt'],longitude=entry['longitude'],latitude=entry['latitude'],size_m=entry['size_m'],
        seed=entry['damage_seed'],water_screen=water,files=files,sha256={k:sha(out/v) for k,v in files.items()},before_pixels_sha256=image_hash(out/files['before']),
        camera=scene['views']['ortho'],applied_damage_buildings=scene['applied_damage_buildings'],render_quality=quality,
        requested_damage=entry['damage_plan'],actual_damage=scene['damage'],source_snapshot=scene['source_snapshot'],
        damage_layout=entry.get('damage_layout',INDEPENDENT_DAMAGE_LAYOUT),
        building_damage_criteria=entry.get('building_damage_criteria'),
        buildings=[dict(building_id=b['building_id'],geometry_kind=b['geometry_kind'],texture_kind=b['texture_kind'],
            register_pk=b.get('register_pk'),registry_identity_status=b['registry_identity_status'],
            height_source=b.get('effective_height_source','vworld_original' if b['geometry_kind']=='vworld_original' else b['height_source']),
            height_m=b.get('model_vertical_extent_m',b['estimated_height_m']),
            dimensions=b.get('building_dimensions'),
            roof_source=(b.get('roof_appearance') or {}).get('source','original_or_unmodified')) for b in records],
        interpretation='Synthetic static visual damage using DS rules. Damage is limited to <=15m buildings.')
    if 'distance_agreement' in entry:
        metadata['distance_agreement']=entry['distance_agreement']
    if whole:metadata.update(mask_schema=MASK_SCHEMA,damage_selection=selection,whole_building_mask=scene['whole_building_mask'])
    if flight_height is not None:
        metadata.update(requested_flight_height_m=flight_height,landcover_alignment='map_crop_for_candidate_screening')
    if 'admin_region' in entry:
        metadata.update(admin_region=entry['admin_region'], coverage_size_m=entry['coverage_size_m'])
    if combined:
        metadata.update(combined_mask_schema=COMBINED_SCHEMA,
                        combined_mask_pixels=combined_info['pixels'],
                        combined_object_pixels=combined_info['object_pixels'])
    road_surface_source=scene.get('streets',{}).get('road_surface_source')
    if road_surface_source is not None:metadata['road_surface_source']=road_surface_source
    parking=scene.get('streets',{}).get('parking_occupancy')
    if parking is not None:metadata['parking_occupancy']=parking
    signal_placement=scene.get('streets',{}).get('vehicle_signal_placement')
    if signal_placement is not None:metadata['vehicle_signal_placement']=signal_placement
    api_queries={layer:entry[field] for layer,field in [('traffic_signal','signal_query'),('parking','parking_query')]
                 if field in entry}
    if api_queries:metadata['facility_api']=api_queries
    if street:
        metadata.update(street_schema=STREET_SCHEMA,street_damage=street,
                        street_placement_source=scene['streets']['source'])
    metadata_path=f'{metadata_folder}/{ident}.json'
    write_json(out/metadata_path,metadata)
    pair=dict(id=ident,attempt=entry['attempt'],longitude=entry['longitude'],latitude=entry['latitude'],size_m=entry['size_m'],metadata=metadata_path,
              files=files,water_fraction=water['water_fraction'],damaged_buildings=scene['applied_damage_buildings'])
    if 'admin_region' in entry:
        pair.update(admin_region=entry['admin_region'], coverage_size_m=entry['coverage_size_m'])
    return pair

def verify_pairs(out,accepted,country,expected=None,*,region_geometry=None):
    checks={'pair_count':expected is None or len(accepted)==expected,'unique_ids':len({r['id'] for r in accepted})==len(accepted)}
    extents=[bounds(r['longitude'],r['latitude'],r.get('coverage_size_m',r['size_m'])) for r in accepted]
    boxes=[box(*extent) for extent in extents]
    spatial_index=STRtree(boxes)
    region=prep(region_geometry) if region_geometry is not None else None
    before_hashes=set()
    for index,r in enumerate(accepted):
        m=read_json(out/r['metadata']);prefix=r['id']+':'
        checks[prefix+'nonoverlapping_region']=not any(
            other!=index and overlaps(extents[index],extents[other]) for other in spatial_index.query(boxes[index]))
        if region is not None:
            checks[prefix+'footprint_in_admin_region']=region.covers(boxes[index])
        digest=m.get('before_pixels_sha256') or image_hash(out/m['files']['before'])
        checks[prefix+'unique_before_image']=digest not in before_hashes;before_hashes.add(digest)
        checks[prefix+'files_intact']=all((out/p).is_file() and sha(out/p)==m['sha256'][k] for k,p in m['files'].items())
        if region is None:
            checks[prefix+'center_in_Korea']=country.geometry.contains(Point(r['longitude'],r['latitude']))
        else:
            checks[prefix+'regional_metadata_matches']=(m.get('admin_region')==r['admin_region']
                and m.get('coverage_size_m')==r['coverage_size_m']
                and math.isclose(r['coverage_size_m'],ground_width(m['requested_flight_height_m'])))
        classes=np.array(Image.open(out/m['files']['landcover']));report=fraction_report(classes)
        checks[prefix+'water_under_40pct']=passes_water(report) and abs(report['water_fraction']-r['water_fraction'])<1e-12
        b=Image.open(out/m['files']['before']);a=Image.open(out/m['files']['after']);mask=np.array(Image.open(out/m['files']['mask_ids']))
        binary=np.array(Image.open(out/m['files']['mask_binary']))
        checks[prefix+'aligned_pairs']=b.size==a.size==(mask.shape[1],mask.shape[0])
        expected_damage=bool(m['requested_damage']);whole=m.get('mask_schema')==MASK_SCHEMA
        street=m.get('street_damage')
        damage_pixels=np.isin(mask,[1,2,3]) if whole else mask>0
        checks[prefix+'visible_damage']=bool(np.any(damage_pixels))==expected_damage and set(np.unique(mask)).issubset(set(range(5 if whole else 8))) and np.array_equal(binary,damage_pixels.astype('uint8')*255)
        checks[prefix+'different_RGB']=bool(np.any(np.array(b.convert('RGB'))!=np.array(a.convert('RGB'))))==bool(expected_damage or street)
        if street:
            with Image.open(out/m['files']['street_mask_binary']) as street_image:
                pixels=np.asarray(street_image)
                checks[prefix+'street_mask']=street_image.mode=='L' and street_image.size==a.size and set(np.unique(pixels))=={0,255} and int(np.count_nonzero(pixels))==street['visible_pixels']
            objects=street['objects']
            checks[prefix+'street_states']=all(ob['before']==0 and ob['after'] in (0,1) for ob in objects) and sum(ob['after'] for ob in objects)==street['count']>0
        if m.get('combined_mask_schema')==COMBINED_SCHEMA:
            with (Image.open(out/m['files']['combined_mask_ids']) as combined,
                  Image.open(out/m['files']['combined_mask_color']) as color,
                  Image.open(out/m['files']['damage_type_ids']) as damage_types):
                ids=np.asarray(combined)
                valid=set(np.unique(ids))<=COMBINED_LABELS.keys()
                building_pixels=np.isin(ids,[1,3])
                checks[prefix+'combined_mask']=(
                    combined.mode=='L' and combined.size==a.size and valid
                    and np.array_equal(ids[building_pixels],mask[building_pixels])
                    and np.array_equal(np.asarray(color),np.asarray(COMBINED_PALETTE)[ids])
                    and all(np.count_nonzero(ids==code)==m['combined_mask_pixels'][str(code)] for code in COMBINED_LABELS)
                    and ('admin_region' in m or all(m['combined_object_pixels'][role]>0 for role in OBJECT_CLASSES))
                    and not np.any(np.asarray(damage_types)==6))
        checks[prefix+'render_resolution']=b.size==tuple(m['camera']['resolution'])
        if whole:
            selection=m['damage_selection'];checks[prefix+'exact_damage_count']=selection['passed'] and selection['target_buildings']==damage_count(selection['eligible_buildings'],selection['requested_percent']) and selection['applied_buildings']==len(m['requested_damage'])
            checks[prefix+'whole_building_source_geometry']=m['whole_building_mask']['source_meshes_equal_before']
        flight_height=m.get('requested_flight_height_m')
        if flight_height is None:
            expected_water=Image.fromarray((classes==80).astype('uint8')*255).resize(a.size,Image.Resampling.NEAREST)
            checks[prefix+'aligned_water_mask']=np.array_equal(np.array(expected_water),np.array(Image.open(out/m['files']['water_mask'])))
        else:
            camera=m['camera']
            checks[prefix+'flight_camera']=(
                camera.get('projection')=='perspective'
                and camera.get('flight_height_agl_m')==flight_height
                and math.isclose(camera['camera_location'][2]-camera['center_ground_z_m'],flight_height,abs_tol=1e-4)
                and camera['horizontal_fov_deg']==HORIZONTAL_FOV_DEG
                and camera['shared_camera_before_after']
            )
    if expected is not None:
        image_root = out/'images' if result_json_dir(out) != out else out
        checks['exact_before_file_count']=len(list((image_root/'before').glob('*.png')))==expected
        checks['exact_after_file_count']=len(list((image_root/'after').glob('*.png')))==expected
    result=dict(passed=all(checks.values()),checks=checks,verified_pair_count=len(accepted),expected_pair_count=expected,
                validation_scope='full_completed_dataset' if expected is not None else 'provided_pairs');write_json(result_json_dir(out)/'verification.json',result)
    if not result['passed']:raise RuntimeError('Dataset verification failed; see verification.json')
    return result

def package_batch(out,state):
    rows=state['accepted'];config=state['config']
    json_dir=result_json_dir(out)
    json_prefix='json/' if json_dir != out else ''
    damage_types='masks/damage_types' if json_prefix else 'damage_types'
    region=config.get('admin_region')
    selection=('Non-overlapping nominal ground footprints within the selected administrative boundary, '
               'screened for water, built-up land and visible damage.' if region else
               'Area-random Korean centers, conditioned on known water<40%, WorldCover built-up pixels and visible low-rise damage; not a representative national building survey.')
    write_json(json_dir/'manifest.json',dict(config=config,complete=state['phase']=='complete',pairs=rows,
        sources=state.get('sources'),selection=selection,
        storage_policy='Verified final images/masks/metadata retained; per-region intermediates promptly removed; dataset raw source cache bounded to 2 GiB after acquisition.',
        deduplication_policy='Persistent location registry excludes overlapping image extents and identical before-image RGB-pixel SHA256 across runs; own reservation is reused on resume.'))
    if config.get('mask_schema')==MASK_SCHEMA:
        write_json(json_dir/'mask_definition.json',dict(schema=MASK_SCHEMA,ids={'0':'background','1':'minor','2':'major','3':'destroyed','4':'undamaged'},palette=GRADE_PALETTE,semantics=GRADE_SEMANTICS))
    if config.get('combined_mask_schema')==COMBINED_SCHEMA:
        write_json(json_dir/'combined_mask_definition.json',combined_definition())
    cards=[]
    for r in rows:
        files=r['files']
        images=[('before','재해 전'),('after','재해 후'),
                ('combined_mask_color','통합 마스크') if 'combined_mask_color' in files else ('overlay','피해 표시')]
        cards.append('<section><h2>'+r['id']+f' · 위도 {r["latitude"]:.6f}, 경도 {r["longitude"]:.6f} · 물 {r["water_fraction"]*100:.1f}%</h2><div class="row">'+''.join(
            '<figure><img loading="lazy" src="'+files[k]+'"><figcaption>'+title+'</figcaption></figure>' for k,title in images)+'</div><a href="'+r['metadata']+'">좌표·피해 유형·비율·출처 JSON</a>'+
            (f' · <a href="{files["street_mask_binary"]}">시설물 이진 마스크</a>' if 'street_mask_binary' in files else '')+
            (f' · <a href="{files["combined_mask_ids"]}">통합 ID 마스크</a>' if 'combined_mask_ids' in files else '')+'</section>')
    page='''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>무작위 강풍 피해 데이터셋</title><style>body{font:16px/1.6 system-ui;background:#edf2f5;color:#213b4d;margin:20px}main{max-width:1500px;margin:auto}section{background:white;padding:16px;margin:18px 0;border-radius:8px}h2{font-size:18px}.row{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}figure{margin:0}img{width:100%}a{color:#165f8b}@media(max-width:760px){.row{grid-template-columns:1fr}}</style><main><h1>대한민국 무작위 강풍 피해 데이터셋</h1>'''
    target=config.get('scene_limit',config['count'])
    count_label=f' / {target}' if target is not None else ''
    if region:
        page=page.replace('대한민국 무작위 강풍 피해 데이터셋',html.escape(region['name'])+' 강풍 피해 데이터셋')
        page+=f'<p>격자 후보 {config["grid_candidates"]:,}곳 · 확인 {len(state["attempts"]):,}곳 · <a href="{json_prefix}flight_region.geojson">행정구역 경계</a> · <a href="{json_prefix}flight_grid.json">촬영 후보 격자</a></p>'
    page+=f'<p>{len(rows)}{count_label}쌍 · 장면 범위 {config["size_m"]}m × {config["size_m"]}m · seed {config["seed"]} · 상태 {html.escape(state["phase"])}</p>'
    if config.get('flight_height_m') is not None:
        height=config['flight_height_m']
        page+=f'<p>촬영 중심 지면 위 {height:g}m · 수직 원근 카메라 · 가로 화각 {HORIZONTAL_FOV_DEG:g}° · 평지 기준 영상 폭 약 {ground_width(height):.1f}m. 토지피복 원본은 후보 선별용 지도입니다.</p>'
    page+=f'<p>수역은 ESA WorldCover 2021 v200 약 10m 분류 기준입니다. 현재 사진의 정확한 물 면적을 보증하지 않으며 미확인 픽셀은 채택하지 않습니다. 건물이 있고 실제 피해 마스크가 보이는 위치만 채택합니다. 피해 비율은 합성 설정이며 학습된 통계나 풍속 해석 결과가 아닙니다. 15m 초과 건물은 현재 피해 적용 대상에서 제외합니다.</p><p><a href="{json_prefix}manifest.json">목록 JSON</a> · <a href="{json_prefix}verification.json">검증 결과</a></p>'
    page+=f'<p>이전 실행과도 같은 장소·겹치는 영상 영역·동일 원본 이미지를 제외합니다. 전후 한 쌍은 같은 장소가 맞습니다. 최종 이미지·마스크·JSON을 검증한 뒤 작업 파일을 정리합니다. <a href="{json_prefix}cleanup.json">정리 기록</a></p>'
    if config.get('mask_schema')==MASK_SCHEMA:
        page+=f'<p>피해 비율 {config["damage_percent"]:g}%: 피해 가능한 저층 건물 수에 비율을 곱한 뒤 반올림한 개수에 적용합니다. 영상은 {config["render_size"]} × {config["render_size"]}픽셀입니다. 주 마스크는 건물 전체 등급 0=배경(검정), 4=무피해 건물(흰색), 1=마이너 피해(노랑), 2=메이저 피해(주황), 3=완전 파괴(빨강)입니다. 결손·붕괴 전 형상의 보이는 부분을 칠하며, 건물 밖 잔해는 제외합니다. 기존 DS 피해 부위 마스크는 {damage_types}에 있습니다. <a href="{json_prefix}mask_definition.json">등급 마스크 정의</a></p>'
    if config.get('street_schema')==STREET_SCHEMA:
        page+='<p>국토지리정보원 도로경계면을 기준으로 차량과 가로등을 합성 배치합니다. 교차로 후보가 있는 장면에는 신호등을 배치합니다. 시설물은 0=피해 없음, 1=피해 있음이며, 보이는 피해 객체는 시설물 이진 마스크에서 흰색(255)입니다.</p>'
    if config.get('combined_mask_schema')==COMBINED_SCHEMA:
        page+=f'<p>통합 마스크는 기존 0~4를 사용합니다. 수목과 무피해 시설물은 4, 피해 시설물은 2, 잔해는 배경 0입니다. <a href="{json_prefix}combined_mask_definition.json">통합 마스크 정의</a></p>'
    (out/'report.html').write_text(page+''.join(cards)+'</main></html>',encoding='utf-8')

def run_batch(output_dir=None,*,count=300,size_m=None,seed=None,resume_dir=None,render_size=1024,samples=16,
              max_attempts=None,offline=False,original_only=False,damage_percent=80,flight_height_m=None,
              region_name=None,continue_on_scene_error=False,registry_folder=None,scene_limit=None):
    if resume_dir is not None and output_dir is not None:raise ValueError('Use --resume or --output, not both')
    if resume_dir is not None and region_name is not None:
        raise ValueError('재개할 때는 --resume만으로 지역과 촬영 격자를 복원합니다.')
    if size_m is None:
        size_m=REGION_TERRAIN_SIZE_M if region_name else 500
    if region_name and flight_height_m is None:
        flight_height_m=REGION_FLIGHT_HEIGHT_M
    if ((count is None and not (region_name or resume_dir)) or (count is not None and (count<1 or (not region_name and count>1000)))
            or not 40<=size_m<=1500 or size_m!=int(size_m)):
        raise ValueError('Invalid count or size')
    if resume_dir is None:
        validate_flight_height(flight_height_m,size_m)
    damage_count(1,damage_percent)
    if not 256<=render_size<=4096 or not 1<=samples<=256 or (max_attempts is not None and max_attempts<(count or 1)):
        raise ValueError('Invalid rendering or attempt limit')
    show_vworld_key_status(offline)
    boundary=region_boundary(region_name,offline=offline) if region_name else None
    if boundary is not None:
        seed=secrets.randbits(48) if seed is None else seed
        view_width=ground_width(flight_height_m)
        grid=capture_grid(shape(boundary['geometry']),view_width,seed)
        if not grid or (count is not None and len(grid)<count):
            raise ValueError(f'행정구역 안의 {view_width:.1f}m 촬영 격자 후보는 {len(grid):,}곳입니다. --count 또는 고도를 조정하세요.')
    requested = resume_dir or output_dir
    out = Path(requested).resolve() if requested else new_run_folder(ROOT/'outputs')
    out.mkdir(exist_ok=True,parents=True)
    if not resume_dir and any(path.name != '.batch.lock' for path in out.iterdir()):
        raise ValueError('New output folder must be empty; use --resume for interrupted work')
    print(f'데이터셋 저장 폴더: {out}',flush=True)
    source_root=CACHE/'dataset_source_cache';source_root.mkdir(parents=True,exist_ok=True)
    with batch_lock(out),local_cache(out,source_root):
        if not resume_dir:
            if any(path.name not in ('.batch.lock', '_scratch') for path in out.iterdir()):
                raise ValueError('New output folder must be empty; use --resume for interrupted work')
            make_result_folders(out)
        json_dir=result_json_dir(out)
        structured=json_dir!=out
        file=json_dir/'progress.json'
        if resume_dir:
            state=read_json(file);config=state['config']
            if flight_height_m is not None and flight_height_m!=config.get('flight_height_m'):
                raise ValueError('저장된 촬영 고도가 다릅니다. 처음 사용한 고도로 재개하세요.')
            if config.get('mask_schema')!=MASK_SCHEMA:raise RuntimeError('이전 형식 데이터셋은 그대로 보존됩니다. 건물 전체 등급 마스크는 새 출력 폴더에서 시작하세요.')
            if config.get('combined_mask_schema') not in (None,COMBINED_SCHEMA):
                raise RuntimeError('기존 실행과 통합 마스크 ID 정의가 다릅니다. 0~4 통합 마스크는 새 출력 폴더에서 생성하세요.')
            if config.get('grade_palette')!=GRADE_PALETTE:raise RuntimeError('저장된 등급 색상이 현재 설정과 다릅니다. 기존 결과를 보존하고 새 출력 폴더에서 시작하세요.')
            if config['source_snapshot']!=source_snapshot():raise RuntimeError('Source/pipeline version changed; preserve this dataset and start a new one')
            if config.get('damage_layout') not in (None,LEGACY_SPATIAL_DAMAGE_LAYOUT,SPATIAL_DAMAGE_LAYOUT,THRESHOLD_SPATIAL_DAMAGE_LAYOUT):
                raise RuntimeError('저장된 피해 배치 설정이 현재 버전과 다릅니다.')
            if config.get('building_damage_criteria') not in (None,*DAMAGE_CRITERIA):
                raise RuntimeError('저장된 건물 피해 기준이 현재 버전과 다릅니다.')
            if config.get('classified_road_snapshot'):
                raise RuntimeError('이 데이터셋은 차도·보도 경계 자료로 시작했습니다. 도로경계면만 사용하는 데이터셋은 새 출력 폴더에서 생성하세요.')
            if registry_folder is not None and str(Path(registry_folder).resolve())!=config.get('location_registry_folder'):
                raise ValueError('저장된 위치 중복 검사 폴더가 다릅니다.')
        else:
            seed=secrets.randbits(48) if seed is None else seed
            if boundary is not None:
                print(f'{boundary["properties"]["name"]} · 격자 {len(grid):,}곳 · 촬영 폭 {view_width:.1f}m · 간격 약 {view_width+GRID_GAP_M:.1f}m',flush=True)
                write_json(json_dir/'flight_region.geojson',boundary);write_json(json_dir/'flight_grid.json',grid)
            if max_attempts is None:
                max_attempts=len(grid) if boundary is not None else max(500,count*50)
            config=dict(version=2,count=count,size_m=size_m,seed=seed,render_size=render_size,samples=samples,
                max_attempts=max_attempts,water_limit_exclusive=.4,min_built_up_fraction=.005,source_snapshot=source_snapshot(),original_only=original_only,
                mask_schema=MASK_SCHEMA,damage_percent=damage_percent,grade_palette=GRADE_PALETTE,street_schema=STREET_SCHEMA,
                combined_mask_schema=COMBINED_SCHEMA,damage_layout=THRESHOLD_SPATIAL_DAMAGE_LAYOUT,
                building_damage_criteria=RESCUENET_PROFILE)
            if flight_height_m is not None:
                config['flight_height_m']=flight_height_m
            if registry_folder is not None:
                config['location_registry_folder']=str(Path(registry_folder).resolve())
            if boundary is not None:
                config.update(admin_region=boundary['properties'],coverage_size_m=view_width,grid_gap_m=GRID_GAP_M,
                    grid_candidates=len(grid),grid_sha256=sha(json_dir/'flight_grid.json'),region_sha256=sha(json_dir/'flight_region.geojson'))
            state=dict(phase='initializing',config=config,accepted=[],attempts=[]);write_json(file,state)
        if continue_on_scene_error:
            config['continue_on_scene_error']=True
        if scene_limit is not None:
            if not config.get('admin_region') or config['count'] is not None or not isinstance(scene_limit,int) or scene_limit<1:
                raise ValueError('촬영 쌍의 상한은 지역 전체 격자를 검사하는 작업에서 양의 정수로 지정하세요.')
            config['scene_limit']=scene_limit
        keep_going=config.get('continue_on_scene_error',False)
        flight_height=config.get('flight_height_m')
        view_size=ground_width(flight_height) if flight_height is not None else config['size_m']
        admin_region=config.get('admin_region')
        region_geometry=None
        if admin_region is not None:
            if sha(json_dir/'flight_grid.json')!=config['grid_sha256'] or sha(json_dir/'flight_region.geojson')!=config['region_sha256']:
                raise RuntimeError('저장된 촬영 격자 또는 행정구역 경계가 바뀌었습니다.')
            grid=read_json(json_dir/'flight_grid.json')
            region_geometry=shape(read_json(json_dir/'flight_region.geojson')['geometry'])
        coverage_size=config.get('coverage_size_m',config['size_m'])
        target=config.get('scene_limit',config['count'])
        count_label=str(target) if target is not None else '전체 격자'
        screen=WaterScreen(offline=offline,cache=out/'_scratch/water',read_cache=CACHE/'sampling/worldcover')
        previous_registry=ROOT/'outputs/datasets'
        default_registry=previous_registry if (previous_registry/'location_registry.sqlite3').is_file() else CACHE/'location_registry'
        registry=Registry(config.get('location_registry_folder',default_registry))
        try:
            if 'location_registry_folder' in config:
                registry.import_legacy()
            else:
                archived_manifests=[*previous_registry.glob('wind_damage_*/manifest.json'),
                                    *previous_registry.glob('regional_wind_*/manifest.json'),
                                    *(ROOT/'outputs').glob('20??_??_??_??-??*/json/manifest.json')]
                registry.import_legacy(archived_manifests)
            country=KoreanLand(offline=offline)
            if state.get('sources',{}).get('country') not in (None,country.source):raise RuntimeError('Country boundary version changed during resume')
            state['sources']=dict(country=country.source,water='ESA WorldCover 2021 v200, class 80, approx. 10m, CC BY 4.0; https://esa-worldcover.org/en/data-access')
            if admin_region is not None:
                state['sources']['admin_region']=admin_region
            road_index=None
            parking_snapshot=[]
            notices=set()
            source_failures=set()
            street_cache=CACHE/'official_street_sources'
            if config.get('street_schema')==STREET_SCHEMA:
                archives=road_archives()
                snapshot=road_snapshot(archives)
                if config.setdefault('road_snapshot',snapshot)!=snapshot:
                    raise RuntimeError('도로경계 원본 파일이 이전 실행과 달라졌습니다.')
                installed_parking=road_snapshot(sorted(archives[0].parent.glob(PARKING_ARCHIVE_PATTERN)))
                map_inputs=archives[0].parent
                signal_issue=facility_key_issue(map_inputs,'traffic_signal')
                if not resume_dir:
                    config['parking_boundary_snapshot']=installed_parking
                    config['use_traffic_signal_api']=((signal_issue is None) or
                                                      (street_cache/TRAFFIC_SIGNAL_CACHE).is_file())
                parking_snapshot=config.get('parking_boundary_snapshot',[])
                if not offline and signal_issue and not config.get('use_traffic_signal_api'):
                    show_facility_status(map_inputs,'traffic_signal',dict(status='api_unavailable',api_issue=signal_issue),notices)
                if not parking_snapshot:
                    show_facility_status(map_inputs,'parking',dict(status='no_boundary_file' if not installed_parking else 'no_local_boundary'),notices)
                if parking_snapshot and parking_snapshot!=installed_parking:
                    raise RuntimeError('주차장 경계 ZIP이 이전 실행과 달라졌습니다.')
                cache=CACHE/'road_boundaries';cache.mkdir(exist_ok=True,parents=True)
                with batch_lock(cache):
                    road_index=RoadBoundaryIndex(archives,cache)
                state['sources']['roads']=dict(source='NGII continuous topographic road boundary polygons',archives=snapshot)
                if parking_snapshot:
                    state['sources']['parking_boundary']=parking_snapshot
            verify_pairs(out,state['accepted'],country,region_geometry=region_geometry)
            for pair in state['accepted']:
                m=read_json(out/pair['metadata'])
                reason=registry.claim(pair['longitude'],pair['latitude'],m.get('coverage_size_m',m['size_m']),out,pair['attempt'],m.get('before_pixels_sha256') or image_hash(out/m['files']['before']),state='complete')
                if reason:raise RuntimeError('Existing dataset conflicts with the location registry: '+reason)
            # Resume can finish cleanup interrupted after a successful commit.
            for prior in state['attempts']:
                if prior['status']=='accepted' and any((out/path).exists() for path in prior['runs']):
                    cleanup(out,prior)
            state['phase']='running';write_json(file,state)
            while target is None or len(state['accepted'])<target:
                active=next((r for r in state['attempts'] if r['status'] in ['pending','building']),None)
                if active is None:
                    attempt=len(state['attempts'])+1
                    if admin_region is not None and attempt>len(grid):
                        if config['count'] is None and (state['accepted'] or keep_going):
                            break
                        raise RuntimeError(f'격자 후보를 모두 확인했습니다. 채택된 전후 영상은 {len(state["accepted"]):,}쌍입니다.')
                    if attempt>config['max_attempts']:raise RuntimeError('Candidate limit reached before enough valid pairs; see progress.json')
                    lon,lat=grid[attempt-1] if admin_region is not None else country.point(child_seed(config['seed'],attempt,'coordinate'))
                    active=dict(attempt=attempt,longitude=lon,latitude=lat,size_m=config['size_m'],status='pending',runs=[],mask_schema=MASK_SCHEMA,damage_percent=config['damage_percent'])
                    if admin_region is not None:
                        active.update(admin_region=admin_region,coverage_size_m=coverage_size)
                    state['attempts'].append(active);write_json(file,state)
                lon,lat=active['longitude'],active['latitude'];number=len(state['accepted'])+1
                if road_index is not None:active['street_schema']=STREET_SCHEMA
                if config.get('combined_mask_schema')==COMBINED_SCHEMA:
                    active['combined_mask_schema']=COMBINED_SCHEMA
                if flight_height is not None:
                    active['flight_height_m']=flight_height
                print(f'후보 {active["attempt"]} · 완료 {number-1}/{count_label} · {lat:.6f}, {lon:.6f}',flush=True)
                reason=registry.claim(lon,lat,coverage_size,out,active['attempt'])
                if reason or (admin_region is None and not separated(lon,lat,state['accepted'],coverage_size)):
                    reject_candidate(out,state,registry,active,reason or 'overlap')
                    continue
                if 'damage_plan' not in active and shutil.disk_usage(out).free<2*1024**3:
                    raise RuntimeError('디스크 여유 공간이 2 GiB 미만입니다. 공간을 확보한 다음 재개하세요.')
                stage='water_screen'
                try:
                    water,labels=screen.sample(lon,lat,coverage_size);active['water_screen']=water
                    if not passes_water(water):
                        reject_candidate(out,state,registry,active,'water_or_unknown')
                        continue
                    if water['built_up_fraction']<config['min_built_up_fraction']:
                        reject_candidate(out,state,registry,active,'no_built_up')
                        continue
                    if 'damage_plan' not in active:
                        stage='buildings'
                        print('  건물 자료 조회 및 피해 대상 확인 중',flush=True)
                        with batch_lock(source_root):
                            prune_source_cache(source_root)
                            try:prepared,metrics=prepare(lon,lat,config['size_m'],offline=offline)
                            finally:prune_source_cache(source_root)
                        if flight_height is not None and camera_under_building(prepared,flight_height):
                            reject_candidate(out,state,registry,active,'camera_under_building')
                            continue
                        centers=eligible_buildings(prepared,view_size,original_only=config.get('original_only',False))
                        active['eligible_buildings']=len(centers)
                        if not centers:
                            reject_candidate(out,state,registry,active,'no_eligible_buildings')
                            continue
                        active['damage_layout']=config.get('damage_layout',INDEPENDENT_DAMAGE_LAYOUT)
                        active['building_damage_criteria']=config.get('building_damage_criteria')
                        active['damage_seed']=child_seed(config['seed'],active['attempt'],'damage')
                        distance_report={} if active['damage_layout'] in (SPATIAL_DAMAGE_LAYOUT,THRESHOLD_SPATIAL_DAMAGE_LAYOUT) else None
                        active['damage_plan']=make_plan(centers,active['damage_seed'],damage_percent=config['damage_percent'],
                            centers_m=centers if 'damage_layout' in config else None,
                            criteria=active['building_damage_criteria'],layout=active['damage_layout'],distance_report=distance_report)
                        if distance_report:
                            active['distance_agreement']=distance_report
                        active['status']='building';write_json(file,state)
                    run=None
                    if active['runs']:
                        previous=out/active['runs'][-1]
                        if (previous/'summary.json').exists() and read_json(previous/'summary.json').get('complete') and (previous/'verification.json').exists() and read_json(previous/'verification.json')['passed']:run=previous
                    if run is None:
                        stage='street_layers'
                        street_plan=None
                        if road_index is not None:
                            with batch_lock(source_root):
                                prepared,_=prepare(lon,lat,config['size_m'],offline=offline)
                            if parking_snapshot and 'parking_features' not in active:
                                street_cache.mkdir(exist_ok=True,parents=True)
                                with batch_lock(street_cache):
                                    active['parking_query'],active['parking_features']=collect_parking_features(
                                        prepared,archives[0].parent,street_cache,offline)
                                write_json(file,state)
                            if config.get('use_traffic_signal_api') and 'signal_features' not in active:
                                street_cache.mkdir(exist_ok=True,parents=True)
                                with batch_lock(street_cache):
                                    active['signal_query'],active['signal_features']=collect_signal_features(
                                        prepared,archives[0].parent,street_cache,offline)
                                write_json(file,state)
                            for layer,field in [('parking','parking_query'),('traffic_signal','signal_query')]:
                                if field in active:
                                    show_facility_status(archives[0].parent,layer,active[field],notices)
                            street_labels=labels
                            if coverage_size!=config['size_m']:
                                _,street_labels=screen.sample(lon,lat,config['size_m'])
                            street_plan=dataset_streets(prepared,road_index.query(lon,lat,config['size_m']),street_labels,
                                                        child_seed(config['seed'],active['attempt'],'street_damage'),
                                                        parking_features=active.get('parking_features',()),
                                                        signal_features=active.get('signal_features',()),
                                                        plant_trees=active.get('combined_mask_schema')==COMBINED_SCHEMA,view_size=view_size,
                                                        require_all_facilities=admin_region is None)
                            if street_plan is None:
                                reject_candidate(out,state,registry,active,'no_street_placements')
                                continue
                        relative=f'_scenes/attempt_{active["attempt"]:04d}/run_{len(active["runs"])+1:03d}';active['runs'].append(relative);write_json(file,state)
                        run=out/relative
                        layout_name={
                            THRESHOLD_SPATIAL_DAMAGE_LAYOUT['method']: '펄린 점수로 등급 결정 · xBD 거리별 보정',
                            SPATIAL_DAMAGE_LAYOUT['method']: '펄린 노이즈 · xBD 거리별 보정',
                            LEGACY_SPATIAL_DAMAGE_LAYOUT['method']: '펄린 노이즈',
                        }.get(active.get('damage_layout', {}).get('method'), '무작위')
                        print(f'  {len(active["damage_plan"])}개 건물에 피해 적용 ({layout_name} 배치) · 전후 영상 생성 중',flush=True)
                        stage='blender'
                        with batch_lock(source_root),(out/'generation.log').open('a',encoding='utf-8') as log,redirect_stdout(log):
                            try:generate_region(lat,lon,config['size_m'],output_dir=run,damage_grade='major',seed=active['damage_seed'],render_size=config['render_size'],
                                    samples=config['samples'],offline=offline,damage_plan=active['damage_plan'],dataset_mode=True,whole_building_masks=True,street_plan=street_plan,
                                    combined_masks=active.get('combined_mask_schema')==COMBINED_SCHEMA,flight_height_m=flight_height,
                                    render_timeout=900 if keep_going else None)
                            finally:prune_source_cache(source_root)
                    reason=registry.claim(lon,lat,coverage_size,out,active['attempt'],image_hash(run/'before_ortho.png'))
                    if reason:
                        reject_candidate(out,state,registry,active,reason)
                        continue
                    stage='export_validation'
                    staging=TemporaryDirectory(prefix='pair_',dir=out/'_scratch') if keep_going else nullcontext(str(out))
                    with staging as location:
                        staged=Path(location)
                        pair=export_pair(staged,active,run,water,labels,number,structured=structured)
                        if pair is None:
                            reject_candidate(out,state,registry,active,'no_visible_damage')
                            continue
                        verify_pairs(staged,[pair],country,region_geometry=region_geometry)
                        if keep_going:
                            stage='publish'
                            publish_pair(staged,out,pair)
                except Exception as error:
                    if isinstance(error,(MapSourceError,VWorldKeyError,GisFailure)) and str(error) not in source_failures:
                        source_failures.add(str(error))
                        print(f'[API 경고] {error}',file=sys.stderr,flush=True)
                    if (not keep_going or stage=='publish'
                            or isinstance(error,OSError) and error.errno in STORAGE_ERRORS):
                        raise
                    failures=record_scene_error(out,active,stage,error)
                    active['status']='pending' if failures<2 else 'skipped_scene_error'
                    compact_attempt(active)
                    registry.release(out,active['attempt'])
                    write_json(file,state)
                    cleanup(out,active)
                    screen.close()
                    screen=WaterScreen(offline=offline,cache=out/'_scratch/water',read_cache=CACHE/'sampling/worldcover')
                    action='다시 시도' if failures<2 else '건너뜀'
                    print(f'  {action} · {stage} · {type(error).__name__} · {lat:.6f}, {lon:.6f}',flush=True)
                    continue
                active['status']='accepted';active['pair_id']=pair['id'];state['accepted'].append(pair)
                if keep_going:
                    compact_attempt(active)
                write_json(file,state)
                if not keep_going or len(state['accepted'])==1 or len(state['accepted'])%25==0:
                    package_batch(out,state)
                registry.claim(lon,lat,coverage_size,out,active['attempt'],image_hash(out/pair['files']['before']),state='complete')
                cleaned=cleanup(out,active)
                print(f'  작업 파일 정리 · 누적 {cleaned["removed_bytes_total"]/1024**2:.1f} MiB 회수 · 정리 대기 {len(cleaned["pending"])}건',flush=True)
                print(f'  저장 완료: {pair["id"]} · 수역 {water["water_fraction"]*100:.1f}% · 피해 건물 {pair["damaged_buildings"]}개',flush=True)
            expected=config['count'] if config['count'] is not None else len(state['accepted'])
            verify_pairs(out,state['accepted'],country,expected=expected,region_geometry=region_geometry);state['phase']='complete';state.pop('error',None);write_json(file,state);package_batch(out,state)
            cleanup(out,finished=True)
            image_root=out/'images' if structured else out
            location=f'데이터셋 생성 완료: {len(state["accepted"])}쌍\n저장 폴더: {out}\n결과 화면: {out / "report.html"}\n재해 전: {image_root / "before"}\n재해 후: {image_root / "after"}\n피해 마스크: {out / "masks"}\nJSON: {json_dir}\n'
            if road_index is not None:location+=f'시설물 이진 마스크: {out / "masks/street_binary"}\n'
            if config.get('combined_mask_schema')==COMBINED_SCHEMA:
                location+=f'통합 마스크: {out / "masks/combined"}\n'
            (out/'저장위치.txt').write_text(location,encoding='utf-8');recent=ROOT/'outputs/최근_데이터셋_저장위치.txt';recent.parent.mkdir(parents=True,exist_ok=True);recent.write_text(location,encoding='utf-8')
            print('\n'+location,flush=True);return out
        except BaseException as exc:
            state['phase']='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed';state['error']=dict(type=type(exc).__name__,message=str(exc)[:600]);write_json(file,state)
            # Keep compact failure evidence; resume can regenerate the temporary
            # scene from saved coordinates/seed without retaining large files.
            errors=out/'errors';errors.mkdir(exist_ok=True)
            for item in state['attempts']:
                if item['status'] not in ['pending','building']:continue
                for relative in item.get('runs',[]):
                    run_path=(out/relative).resolve()
                    if not run_path.is_relative_to(out/'_scenes'):raise ValueError('Invalid failure-log path')
                    for name in ['blender.log','error_report.json']:
                        source=run_path/name
                        if source.is_file():
                            target_dir=json_dir/'errors' if source.suffix=='.json' else errors
                            copy_atomic(source,target_dir/f'attempt_{item["attempt"]}_{run_path.name}_{name}')
            cleanup(out,finished=True)
            print(f'중단 기록 저장: {out}\n같은 폴더를 --resume 인자로 지정하면 이어서 실행합니다.',file=sys.stderr,flush=True);raise
        finally:screen.close();registry.close()

def main():
    p=argparse.ArgumentParser(description='재해 전후 영상과 마스크를 생성합니다. --region으로 지역별 촬영 격자를 사용합니다.')
    target=p.add_mutually_exclusive_group()
    target.add_argument('--count',type=int,default=300,help='채택할 재해 전후 영상 쌍 수 (기본 300)')
    target.add_argument('--all',action='store_true',help='지정한 지역의 모든 촬영 후보를 검사합니다.')
    p.add_argument('--size',type=int,help='지형을 생성할 범위(m). 무작위 500m, 지역 지정 240m가 기본입니다.')
    p.add_argument('--seed',type=int)
    p.add_argument('--region',help='행정구역 이름 또는 코드. 예: 서울, 경기도 수원시, 서울 동작구. 기본 촬영 고도 150m.')
    p.add_argument('--skip-scene-errors',action='store_true',help='개별 구역 오류는 한 번 재시도한 뒤 기록하고 다음 구역으로 넘어갑니다.')
    p.add_argument('--plan-only',action='store_true',help='지정 지역의 촬영 후보 수만 확인합니다.')
    p.add_argument('--output',type=Path);p.add_argument('--resume',type=Path,help='중단된 데이터셋 폴더. 저장된 설정과 seed를 유지합니다.')
    p.add_argument('--render-size',type=int,default=1024);p.add_argument('--samples',type=int,default=16);p.add_argument('--max-attempts',type=int,help='후보 한도, 기본 max(500, 요청 쌍 수 × 50)');p.add_argument('--offline',action='store_true')
    p.add_argument('--damage-percent',type=float,help='피해 가능한 저층 건물 중 피해 비율 0~100%%. 기본 80%%, 개수 반올림.')
    p.add_argument('--original-only',action='store_true',help='피해 대상은 원본 VWorld 모델만 선택합니다. 주변 보완 건물은 유지합니다.')
    p.add_argument('--flight-height',type=float,metavar='M',help='촬영 중심 지면 기준 수직 원근 카메라 높이(m)')
    a=p.parse_args()
    if (a.all or a.plan_only) and (not a.region or a.resume):
        p.error('--all과 --plan-only는 새 실행에서 --region과 함께 사용하세요.')
    try:
        if a.plan_only:
            show_vworld_key_status(a.offline)
            altitude=REGION_FLIGHT_HEIGHT_M if a.flight_height is None else a.flight_height
            validate_flight_height(altitude,REGION_TERRAIN_SIZE_M if a.size is None else a.size)
            width=ground_width(altitude)
            boundary=region_boundary(a.region,offline=a.offline)
            candidates=capture_grid(shape(boundary['geometry']),width,a.seed or 0)
            print(f'{boundary["properties"]["name"]} · 격자 {len(candidates):,}곳 · 높이 {altitude:g}m · 촬영 폭 {width:.1f}m · 간격 약 {width+GRID_GAP_M:.1f}m')
            print('이 후보 수에는 수역, 건물, 기존 데이터셋과의 중복 검사에서 제외될 위치도 포함됩니다.')
            return 0
        percent=a.damage_percent if a.damage_percent is not None else input_damage_percent() if len(sys.argv)==1 else 80.
        run_batch(a.output,count=None if a.all else a.count,size_m=a.size,seed=a.seed,resume_dir=a.resume,
                  render_size=a.render_size,samples=a.samples,max_attempts=a.max_attempts,
                  offline=a.offline,original_only=a.original_only,damage_percent=percent,
                  flight_height_m=a.flight_height,region_name=a.region,continue_on_scene_error=a.skip_scene_errors)
    except KeyboardInterrupt:return 130
    except Exception as exc:print('데이터셋 생성 실패:',str(exc),file=sys.stderr,flush=True);return 1
    return 0

if __name__=='__main__':raise SystemExit(main())
