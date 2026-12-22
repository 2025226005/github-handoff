"""User-selected coordinate -> one aligned before/after image pair and DS masks."""
import argparse,collections,html,math,random,re,secrets,shutil,sys
from contextlib import redirect_stdout
from pathlib import Path
from runtime import CACHE,ROOT,read_json,write_json,new_run_folder,make_result_folders
import numpy as np
from PIL import Image
from prepare_region import prepare
from generate_region import generate_region
from road_building_conflicts import apply_mapped_road_building_check,apply_road_building_check
from generate_dataset import batch_lock,eligible_buildings
from damage_profiles import (RESCUENET_PROFILE,LEGACY_SPATIAL_DAMAGE_LAYOUT,THRESHOLD_SPATIAL_DAMAGE_LAYOUT,make_plan,make_profile,
                             sample_rescuenet,damage_count,input_damage_percent,selection_report)
from dataset_storage import local_cache,cleanup,prune_source_cache
from severity_masks import SCHEMA as MASK_SCHEMA
from combined_masks import MASK as COMBINED_IDS, COLOR as COMBINED_COLOR, DEFINITION as COMBINED_DEFINITION
from flight_camera import camera_under_building, ground_width, validate_flight_height
from coordinate_street_sources import DEFAULT_INPUTS,collect_coordinate_sources,facility_key_issue,show_facility_status
from map3d_sources import MapSourceError,VWorldKeyError,show_vworld_key_status
from gis_client import GisFailure
from prepare_coordinate_streets import coordinate_streets
from road_boundary_index import RoadBoundaryIndex,road_archives


def validate_settings(latitude,longitude,size_m,render_size,samples,grade):
    if not all(math.isfinite(v) for v in [latitude,longitude,size_m]):raise ValueError('좌표와 범위는 유한한 숫자여야 합니다.')
    if not 33<=latitude<=39 or not 124<=longitude<=132:raise ValueError('위도(33~39), 경도(124~132) 순서의 국내 WGS84 좌표를 입력하세요.')
    if size_m!=int(size_m) or not 40<=size_m<=1500:raise ValueError('범위는 40~1500m 사이의 정수여야 합니다.')
    if not 256<=render_size<=4096 or not 1<=samples<=256:raise ValueError('해상도는 256~4096, samples는 1~256입니다.')
    if grade not in ['random','minor','major','destroyed']:raise ValueError('지원하지 않는 피해 등급입니다.')


def organize_pair_assets(out, metadata, page):
    make_result_folders(out)
    paths = {}
    for source in [*out.iterdir(), *(out/'street_damage').glob('*')]:
        if not source.is_file():
            continue
        if source.suffix.lower() in {'.json', '.geojson'}:
            category = 'json'
        elif source.suffix.lower() == '.png':
            category = 'masks' if 'mask' in source.stem or source.stem.startswith('combined_objects_raw') else 'images'
        else:
            continue
        relative = source.relative_to(out)
        target = out/category/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            raise FileExistsError(f'결과 파일 충돌: {target}')
        source.rename(target)
        paths[relative.as_posix()] = target.relative_to(out).as_posix()
    paths['pair_metadata.json'] = 'json/pair_metadata.json'
    metadata['files'] = {key:paths.get(path,path) for key,path in metadata['files'].items()}
    for key in ('buildings','mask_definition'):
        metadata[key] = paths[metadata[key]]
    if 'street_damage' in metadata:
        street = metadata['street_damage']
        street['orthophoto_mask'] = paths[street['orthophoto_mask']]
        if 'examples' in street:
            street['examples'] = paths[street['examples']]
        else:
            write_json(out/metadata['files']['street_damage_states'],street)
    return re.sub(r'(href|src)="([^"]+)"',
                  lambda match: f'{match[1]}="{paths.get(match[2],match[2])}"',page)


def package_pair(out,latitude,longitude,size,seed,grade,damage_plan,eligible_count,damage_percent,*,layout,distance_report):
    scene=read_json(out/'scene_measurements.json');verification=read_json(out/'verification.json')
    if not verification['passed']:raise RuntimeError('전후 영상 검증에 실패했습니다. verification.json을 확인하세요.')
    files=dict(before='before_ortho.png',after='after_ortho.png',mask_ids='building_damage_mask_ids_ortho.png',
               mask_binary='building_damage_mask_binary_ortho.png',mask_color='building_damage_mask_color_ortho.png',overlay='building_damage_overlay_ortho.png',
               damage_type_ids='damage_mask_ids_ortho.png',damage_type_binary='damage_mask_binary_ortho.png')
    combined_link=''
    if verification['checks'].get('combined_mask_aligned'):
        files.update(combined_mask_ids=COMBINED_IDS,combined_mask_color=COMBINED_COLOR,combined_mask_definition=COMBINED_DEFINITION)
        combined_link=(f'<h2>통합 마스크</h2><p>기존 0~4를 사용합니다. 수목과 무피해 시설물은 4, 피해 시설물은 2, 잔해는 배경 0입니다. '
                       f'<a href="{COMBINED_IDS}">학습용 ID PNG</a> · <a href="{COMBINED_DEFINITION}">클래스 정의</a></p>'
                       f'<figure><img loading="lazy" src="{COMBINED_COLOR}" alt="통합 마스크"></figure>')
    before=np.array(Image.open(out/files['before']).convert('RGB'));after=np.array(Image.open(out/files['after']).convert('RGB'))
    mask=np.array(Image.open(out/files['mask_ids']));binary=np.array(Image.open(out/files['mask_binary']))
    selection=selection_report(eligible_count,damage_percent,damage_plan,scene['damage']);has_damage=bool(damage_plan)
    street_damage=scene.get('street_damage')
    camera=scene['views']['ortho']
    perspective=camera.get('projection')=='perspective'
    damaged=np.isin(mask,[1,2,3]);blend_proof=read_json(out/'blender_artifact.json')
    checks=dict(aligned=before.shape==after.shape and before.shape[:2]==mask.shape==binary.shape,
        RGB_change_matches_selection=bool(np.any(before!=after))==bool(has_damage or street_damage),damage_visibility_matches_selection=bool(np.any(damaged))==has_damage,
        exact_damage_building_count=selection['passed'],whole_building_masks_verified=read_json(out/'building_mask_definition.json')['passed'],
        valid_grade_ids=set(np.unique(mask)).issubset(set(range(5))),binary_matches=np.array_equal(binary,damaged.astype('uint8')*255),
        blender_saved=(out/'model.blend').is_file() and (out/'model.blend').stat().st_size>0,
        blender_images_embedded=blend_proof['all_file_images_packed'],blender_original_preserved=blend_proof['original_geometry_unchanged'],
        blender_has_before_after={'01_BEFORE','02_AFTER'}.issubset(set(blend_proof['scenes'])))
    if combined_link:
        checks['combined_mask_files']=all((out/files[key]).is_file() for key in (
            'combined_mask_ids','combined_mask_color','combined_mask_definition'))
    if street_damage:
        from run_street_damage_examples import make_comparison, threshold_mask
        examples_path=street_damage.get('examples')
        raw=out/'street_damage_mask_raw_ortho.png'
        mask_name=street_damage['orthophoto_mask'] if examples_path else 'street_damage_mask_ids_ortho.png'
        if raw.is_file():
            street_mask=threshold_mask(raw)
            if not examples_path:
                street_mask=street_mask.point([0]*255+[3])
        else:
            with Image.open(out/mask_name) as cached_mask:
                street_mask=cached_mask.copy()
        checks['street_mask_aligned']=street_mask.size==(before.shape[1],before.shape[0])
        if examples_path:
            details=out/examples_path
            examples=read_json(details)['examples']
            checks['street_examples_have_binary_states']=len(examples)==street_damage['count'] and all(
                row['before']==0 and row['after']==1 for row in examples)
            if not perspective:
                checks['street_mask_nonempty']=street_mask.getextrema()==(0,255)
            make_comparison(details.parent)
            files['street_damage_states']=examples_path
        else:
            rows=street_damage['objects']
            checks['street_states_are_binary']=all(row['before']==0 and row['after'] in (0,1) for row in rows)
            checks['street_damage_count_matches']=sum(row['after'] for row in rows)==street_damage['count']
            checks['street_mask_ids']=street_mask.mode=='L' and set(np.unique(street_mask)).issubset({0,3})
            street_damage={**street_damage,'objects':[{**row,'after':3*row['after']} for row in rows],
                           'orthophoto_mask':mask_name,'mask_values':[0,3]}
            files['street_damage_states']='street_damage_states.json'
            write_json(out/files['street_damage_states'],street_damage)
        street_mask.save(out/street_damage['orthophoto_mask'])
        raw.unlink(missing_ok=True)
        files['street_damage_mask']=street_damage['orthophoto_mask']
    write_json(out/'pair_verification.json',dict(passed=all(checks.values()),checks=checks))
    if not all(checks.values()):raise RuntimeError('유효한 피해 영상 쌍이 없습니다. pair_verification.json을 확인하세요.')
    quality=read_json(out/'quality_verification.json')
    grades=dict(collections.Counter(d['grade'] for d in scene['damage'] if d['applied']))
    metadata=dict(latitude=latitude,longitude=longitude,size_m=size,seed=seed,geometry_mode='vworld',requested_grade=grade,
        camera=scene['views']['ortho'],files=files,requested_damage=damage_plan,actual_damage=scene['damage'],applied_grade_counts=grades,
        damage_layout=layout,
        building_damage_criteria=RESCUENET_PROFILE,
        applied_damage_buildings=scene['applied_damage_buildings'],source_snapshot=scene['source_snapshot'],render_quality=quality,
        buildings='building_records.json',mask_definition='building_mask_definition.json',mask_schema=MASK_SCHEMA,damage_selection=selection,blender_file='model.blend',
        manual_coordinate=True,water_filter_applied=False,location_deduplication_applied=False,
        interpretation='Synthetic static visual damage. Whole visible pre-damage building labels: 0 background, 1 minor, 2 major, 3 destroyed, 4 undamaged. Binary mask marks only damage IDs 1..3. DS01..07 type masks are supplemental. '
            'Only eligible buildings up to 15m are damaged.')
    if distance_report is not None:
        metadata['distance_agreement']=distance_report
    street_note=''
    street_cards=''
    if 'streets' in scene:
        metadata['streets']=scene['streets']
        area_sources=scene['streets'].get('area',{})
        if 'official_sources' in scene['streets']:
            sources=scene['streets']['official_sources']
            surface_source=scene['streets'].get('road_surface_source',{}).get('source','road_boundary_only')
            source_label={
                'carriageway_and_sidewalk':'국가기본도 차도·보도 경계',
                'carriageway_only':'국가기본도 차도 경계',
                'sidewalk_only':'도로경계면에서 국가기본도 보도를 분리',
                'road_boundary_only':'도로경계면 사용 · 차도·보도 세부 경계 미확인',
            }[surface_source]
            street_note=(f'<p>{source_label}. 원본 좌표 가로등 {sources["surveyed_lamps"]}개, 도로변 위치 보정 {sources["adjusted_lamps"]}개, '
                         f'산림청 가로수 {sources["street_trees"]}개, 횡단보도 {sources["crosswalk_markings"]}개. '
                         '조회·배치·위치 충돌은 <a href="official_street_sources.geojson">공공자료 기록</a>에서 확인할 수 있습니다.</p>')
            if 'traffic_signal' in sources:
                street_note+=(f'<p>차량 신호등 공식 좌표 {sources["official_vehicle_signals"]}개, '
                              f'교차로 추정 배치 {sources["synthetic_vehicle_signals"]}개.</p>')
            parking=scene['streets'].get('parking_occupancy')
            if parking is not None:
                parked=sum(lot['visible_vehicles'] for lot in parking['lots'])
                unmatched=len(parking['points_without_matching_boundary'])
                street_note+=f'<p>주차장 점유 목표 50%. 화면에 보이는 주차 차량 {parked}대, 경계 미확인 주차장 기준점 {unmatched}곳.</p>'
        elif 'road_source' in area_sources:
            lamps=area_sources.get('streetlights_used',0)
            alignment=area_sources.get('streetlight_alignment',{})
            moved=alignment.get('moved',0)
            withheld=alignment.get('source_points',lamps)-lamps
            building_check=area_sources.get('road_building_conflicts')
            if 'review_points' in alignment:
                checked=alignment['on_aerial_reviewed_roadside']
                street_note=f'<p>도로는 국토지리정보원 도로경계면을 사용했습니다. 항공영상으로 일부 보도·녹지를 구분했습니다. 행정안전부 원본 좌표 중 {lamps}개를 그대로 배치했습니다. 그중 {checked}개가 항공영상으로 구분한 보도·녹지에 있습니다. 모델과 충돌하는 {withheld}개는 Blender의 STREETLIGHT_SOURCE_REVIEW 컬렉션에 원본 위치 마커로 보존했습니다.</p>'
            else:
                street_note=f'<p>도로는 국토지리정보원 도로경계면, 해안은 국립해양조사원 해안선을 사용했습니다. 행정안전부 자료로 가로등 {lamps}개를 배치했고, 그중 {moved}개는 도로 가장자리로 보정했습니다. 중복·충돌·위치 불명확으로 {withheld}개를 보류했습니다.</p>'
            if building_check is not None:
                street_note+=f'<p>도로 중첩 검사에서 보완 건물 {building_check["excluded"]}개를 생성에서 제외했고, {building_check["review"]}개를 검토 대상으로 기록했습니다. <a href="road_building_conflicts.json">도로–건물 검사 기록</a></p>'
        else:
            street_note='<p>도로·보도·식생·차량·신호등·가로등은 항공영상을 참고한 배치입니다.</p>'
        if scene['streets'].get('terrain',{}).get('appearance')=='vworld_aerial':
            street_note+='<p>지면은 VWorld 항공영상 텍스처를 사용하고, 도로는 별도 3D 표면으로 생성했습니다.</p>'
        street_note+='<p>Blender에서 CAM_STREET_EYE_1_7M 카메라로 거리 눈높이에서 볼 수 있습니다.</p>'
    if street_damage:
        metadata['street_damage']=street_damage
        pixel_label='0/3' if street_damage.get('mask_values') else '0/255'
        street_cards=(f'<h2>시설물 피해 {street_damage["count"]}개</h2>'
                      f'<p><a href="{files["street_damage_mask"]}">정사영상 시설물 마스크 {pixel_label}</a> · '
                      f'<a href="{files["street_damage_states"]}">객체별 유형과 라벨</a></p>')
        if 'examples' in street_damage:
            for role,label in [('traffic_signal','신호등'),('streetlight','가로등'),('vehicle','자동차')]:
                path=f'street_damage/{role}_comparison.png'
                street_cards+=f'<figure><figcaption>{label} 전후와 마스크</figcaption><a href="{path}"><img loading="lazy" src="{path}" alt="{label} 피해 전후"></a></figure>'
    if perspective:
        street_note+=(f'<p>촬영 중심 지면 위 {camera["flight_height_agl_m"]:g}m에서 수직으로 내려다본 원근 영상입니다. '
                      f'평지 기준 영상 폭은 약 {camera["nominal_ground_width_m"]:.1f}m입니다.</p>')
    mode='VWorld 원본 우선 모델'
    note='연결되는 VWorld 원본 메시·텍스처를 우선 사용하고 부족한 부분은 실제 윤곽 기반 형상과 유사 외관으로 보완합니다.'
    warning='' if quality['passed'] else '<p class="warning">일부 피해 건물은 가림 또는 작은 크기 때문에 개별 가시성 기준을 통과하지 못했습니다. quality_verification.json을 확인하세요.</p>'
    cards=''.join(f'<figure><figcaption>{label}</figcaption><a href="{files[key]}"><img src="{files[key]}" alt="{label}"></a></figure>'
                  for key,label in [('before','재해 이전'),('after','재해 이후'),('overlay','건물 전체 피해 등급'),('mask_color','건물 전체 등급 마스크')])
    page=f'''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>입력 좌표 강풍 피해 전후</title><style>body{{font:16px/1.6 system-ui;background:#edf2f5;color:#213b4d;margin:24px}}main{{max-width:1400px;margin:auto}}.grid{{display:grid;grid-template-columns:1fr 1fr;gap:18px}}figure{{margin:0;padding:12px;background:white}}img{{width:100%;height:auto}}figcaption{{font-weight:700}}a{{color:#165f8b}}.warning{{background:#fff0cc;padding:12px}}@media(max-width:760px){{.grid{{grid-template-columns:1fr}}}}</style>
<main><h1>입력 좌표 · 재해 이전/이후</h1><p>위도 {latitude:.7f} · 경도 {longitude:.7f} · {size}m × {size}m · {mode}</p>
<p>{html.escape(note)}</p>{street_note}<p>피해 적용 {scene['applied_damage_buildings']}개 건물 · 마이너 피해 {grades.get('minor',0)} / 메이저 피해 {grades.get('major',0)} / 완전 파괴 {grades.get('destroyed',0)} · seed {seed}</p>
<p>요청 {damage_percent:g}% · 피해 가능한 저층 건물 {eligible_count}개 × 비율을 반올림한 {selection['target_buildings']}개에 적용했습니다. 주 마스크는 건물 전체를 0=배경(검정), 4=무피해 건물(흰색), 1=마이너 피해(노랑), 2=메이저 피해(주황), 3=완전 파괴(빨강)로 표시합니다. 붕괴·결손도 피해 전 건물 형상을 기준으로 칠하며 가려진 부분과 건물 밖 잔해는 제외합니다.</p>{warning}<div class="grid">{cards}</div>
<p><a href="model.blend">재해 이전·이후 Blender 파일</a> · <a href="pair_metadata.json">좌표·건물별 피해 등급/비율 JSON</a> · <a href="building_records.json">건물·대장·출처</a> · <a href="building_mask_definition.json">등급 마스크 정의</a> · <a href="building_damage_mask_ids_ortho.png">학습용 건물 전체 등급 ID 마스크</a> · <a href="building_damage_mask_binary_ortho.png">피해 건물 이진 마스크</a> · <a href="damage_mask_ids_ortho.png">보조 DS 피해 부위 마스크</a> · <a href="pair_verification.json">영상 쌍 검증</a> · <a href="quality_verification.json">피해 가시성 검증</a></p>
{combined_link}{street_cards}<p>수동 지정 위치이므로 무작위 지역 수역 필터와 중복 제외를 적용하지 않습니다. 같은 좌표를 다시 시험할 수 있습니다. 피해는 합성 규칙이며 실제 강풍 해석이나 데이터셋에서 학습한 확률이 아닙니다.</p></main></html>'''
    page=organize_pair_assets(out,metadata,page)
    write_json(out/'json/pair_metadata.json',metadata)
    (out/'report.html').write_text(page,encoding='utf-8')
    (out/'README.md').write_text(f'''# 좌표 입력형 강풍 피해 영상 쌍

{mode}. {note}

범위는 입력 좌표 중심 {size}m × {size}m이며 반경이 아닙니다. 북쪽 위 정사영상 전후 한 쌍은 같은 카메라·조명·해상도를 사용합니다.
전후 영상과 오버레이는 `images`, 마스크는 `masks`에 있습니다. `report.html`에서 비교하고 `json/pair_metadata.json`에서 건물별 피해 등급·요청 비율·실현 비율을 확인하세요. 주 마스크는 건물 전체 등급 0=배경(검정), 4=무피해 건물(흰색), 1=minor, 2=major, 3=destroyed입니다. 결손/붕괴 전 원래 형상의 보이는 영역을 칠합니다. DS01~07 피해 부위 마스크는 보조 자료입니다.

대장 자동 연결은 후보이며 완전한 식별을 보증하지 않습니다. 추정 골조·바탕층은 실제 구조 복원이 아닙니다. 피해 가능한 저층 건물 {eligible_count}개 중 {damage_percent:g}%를 반올림한 {selection['target_buildings']}개에 적용했습니다. 면적 25㎡ 이상, 영상 안 8m 여유, 높이 15m 이하가 대상입니다. 피해 비율과 등급은 합성 설정입니다. 금속 판재 지붕으로 확인되지 않으면 DS02 접힘을 적용하지 않습니다.

`model.blend`를 함께 저장합니다. 01_BEFORE=재해 이전, 02_AFTER=재해 이후, 03_DAMAGE_MASK=DS 피해 부위, 04_WHOLE_BUILDING_GRADE=건물 전체 등급 장면입니다. 텍스처는 내장하므로 임시 자료 정리 후에도 열 수 있습니다. GLB는 저장하지 않습니다. 최종 이미지·Blender·출처·검증 JSON은 보존하고 임시 자료를 정리합니다. 피해 이진 마스크는 ID 1~3만 255이며 무피해 건물(ID 4)과 배경(ID 0)은 0입니다. 대용량 원본 텍스처·대장과 기존 결과는 보존합니다.
수동 위치는 수역 필터·중복 제외 대상이 아닙니다. 수역/고층 위주로 피해 대상이 없으면 다른 좌표 또는 범위를 선택하세요.

출처: VWorld 지도 건물 윤곽/항공사진 및 선택 시 3D 타일, 사용자 확보 국토교통부 건축물대장 2026-09.
Produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.
''',encoding='utf-8')
    return metadata


def generate_pair(latitude,longitude,*,size_m=500,output_dir=None,seed=None,render_size=1024,samples=16,
                  grade='random',offline=False,damage_percent=80,street_config=None,map_data=None,flight_height_m=None):
    validate_settings(latitude,longitude,size_m,render_size,samples,grade)
    validate_flight_height(flight_height_m,size_m)
    view_size=ground_width(flight_height_m) if flight_height_m is not None else size_m
    damage_count(1,damage_percent)
    if street_config is not None:
        if [longitude,latitude]!=street_config['origin_wgs84']:
            raise ValueError('거리 지도 설정의 중심 좌표와 입력 좌표가 다릅니다.')
        minimum=street_config.get('minimum_size_m',0)
        if size_m<minimum:
            raise ValueError(f'거리 요소 전체를 담으려면 범위가 {minimum}m 이상이어야 합니다.')
    seed=secrets.randbits(48) if seed is None else seed
    out=Path(output_dir).resolve() if output_dir else new_run_folder(ROOT/'outputs')
    if out.exists() and any(out.iterdir()):raise ValueError('기존 결과를 보호하기 위해 새 폴더 또는 빈 폴더를 지정하세요.')
    out.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(out).free<2*1024**3:raise RuntimeError('남은 용량이 2GiB 미만입니다. 공간을 확보한 뒤 실행하세요.')
    print(f'저장 폴더: {out}\n범위: {int(size_m)}m × {int(size_m)}m\n피해 seed: {seed}',flush=True)
    show_vworld_key_status(offline)
    source=CACHE/'coordinate_source_cache';source.mkdir(parents=True,exist_ok=True)
    with batch_lock(out),local_cache(out,source):
        try:
            make_result_folders(out)
            with batch_lock(source):
                prune_source_cache(source)
                try:
                    prepared,metrics=prepare(longitude,latitude,int(size_m),offline=offline,read_cache=CACHE if map_data is not None else None)
                    prepared=apply_road_building_check(prepared,street_config)
                    if flight_height_m is not None and camera_under_building(prepared,flight_height_m):
                        raise ValueError('촬영 중심이 카메라보다 높은 건물 안에 있습니다. 촬영 중심을 옮겨주세요.')
                    street_plan=None
                    if map_data is not None:
                        road_cache=CACHE/'road_boundaries';road_cache.mkdir(parents=True,exist_ok=True)
                        with batch_lock(road_cache):
                            index=RoadBoundaryIndex(road_archives(map_data),road_cache)
                            mapped=index.query(longitude,latitude,size_m)
                        if not mapped.is_empty:
                            prepared=apply_mapped_road_building_check(prepared,mapped,'NGII road-boundary ZIP files')
                        cache=CACHE/'official_street_sources';cache.mkdir(parents=True,exist_ok=True)
                        print('도로·가로수·가로등·횡단보도·주차장·해안선 자료 조회 중',flush=True)
                        with batch_lock(cache):
                            features=collect_coordinate_sources(prepared,map_data,cache,offline)
                        notices=set()
                        for layer in ('crosswalk','parking','traffic_signal'):
                            show_facility_status(map_data,layer,features['sources'][layer],notices)
                        lamp_status=features['sources']['streetlight']
                        for info in lamp_status.values():
                            show_facility_status(map_data,'streetlight',info,notices)
                        if not lamp_status:
                            issue=None if offline else facility_key_issue(map_data,'streetlight')
                            show_facility_status(map_data,'streetlight',dict(status='no_area_code',api_issue=issue),notices)
                        features['sources']['roads']=dict(archives=index.snapshot, polygon_area_m2=mapped.area)
                        street_plan=coordinate_streets(prepared,mapped,features,seed,offline,view_size=view_size)
                        features['sources']=street_plan['official_sources']
                        features['sources']['roads']['surface_selection']=street_plan['road_surface_source']
                        write_json(out/'official_street_sources.geojson',features)
                    centers=eligible_buildings(prepared,view_size)
                    if not centers:raise RuntimeError('범위 안에 피해 적용 가능한 15m 이하 건물이 없습니다. 다른 좌표 또는 범위를 선택하세요.')
                    layout=THRESHOLD_SPATIAL_DAMAGE_LAYOUT if grade=='random' else LEGACY_SPATIAL_DAMAGE_LAYOUT
                    distance_report={} if grade=='random' else None
                    plan=make_plan(centers,seed,damage_percent=damage_percent,centers_m=centers,
                                   criteria=RESCUENET_PROFILE,layout=layout,distance_report=distance_report)
                    if grade!='random':
                        rng=random.Random(seed)
                        plan={ident:dict(grade=grade,profile=sample_rescuenet(make_profile(rng,grade),grade,rng)) for ident in plan}
                    print(f'피해 대상 {len(plan)}개 / 적용 가능한 저층 건물 {len(centers)}개 · 펄린 노이즈 배치 · 전후 영상 생성 중',flush=True)
                    run=out/'_scenes/run_001'
                    with (out/'generation.log').open('w',encoding='utf-8') as log,redirect_stdout(log):
                        generate_region(latitude,longitude,size_m,output_dir=run,damage_grade='major',seed=seed,render_size=render_size,samples=samples,
                            offline=offline,damage_plan=plan,dataset_mode=True,whole_building_masks=True,save_blend=True,
                            street_config=street_config,street_plan=street_plan,prepared_region=(prepared,metrics),flight_height_m=flight_height_m)
                finally:prune_source_cache(source)
            # Lift final artifacts out of the owned work scene before cleanup.
            for path in run.iterdir():
                destination=out/path.name
                if destination.exists():raise RuntimeError('결과 파일 충돌: '+path.name)
                path.replace(destination)
            summary=read_json(out/'summary.json');summary['output']=str(out);write_json(out/'summary.json',summary)
            scene_plan=read_json(out/'scene_plan.json');scene_plan['output']=str(out);write_json(out/'scene_plan.json',scene_plan)
            metadata=package_pair(out,latitude,longitude,size_m,seed,grade,plan,len(centers),damage_percent,
                                  layout=layout,distance_report=distance_report)
            write_json(out/'json/coordinate_summary.json',dict(complete=True,output=str(out),damaged_buildings=metadata['applied_damage_buildings'],
                applied_grade_counts=metadata['applied_grade_counts'],all_damaged_buildings_visible=metadata['render_quality']['passed']))
        except BaseException as exc:
            write_json(out/'json/coordinate_error.json',dict(complete=False,error_type=type(exc).__name__,message=str(exc)[:1000]))
            for name in ['blender.log','error_report.json','progress.json']:
                path=out/'_scenes/run_001'/name
                if path.is_file():
                    target=out/'json/errors' if path.suffix=='.json' else out/'errors'
                    target.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target/name)
            print(f'실패 기록: {out}',file=sys.stderr,flush=True);raise
        finally:cleanup(out,finished=True)
    files=metadata['files']
    location=f'생성 완료\n저장 폴더: {out}\n결과 화면: {out / "report.html"}\n재해 이전: {out / files["before"]}\n재해 이후: {out / files["after"]}\n건물 전체 등급 마스크: {out / files["mask_ids"]}\nJSON: {out / "json"}\nBlender 파일: {out / "model.blend"}\n'
    if 'street_damage' in metadata:
        location+=f'시설물 피해 마스크: {out / metadata["street_damage"]["orthophoto_mask"]}\n'
    if 'combined_mask_ids' in metadata['files']:
        location+=f'통합 마스크: {out / files["combined_mask_ids"]}\n'
    (out/'저장위치.txt').write_text(location,encoding='utf-8')
    recent=ROOT/'outputs/최근_좌표_저장위치.txt'
    recent.parent.mkdir(parents=True,exist_ok=True);recent.write_text(location,encoding='utf-8')
    print('\n'+location,flush=True)
    if not metadata['render_quality']['passed']:print('일부 피해 건물의 가시성은 검토가 필요합니다. quality_verification.json을 확인하세요.',flush=True)
    return out


def input_coordinate(label,lower,upper):
    while True:
        try:
            value=float(input(label+': ').strip())
            if math.isfinite(value) and lower<=value<=upper:return value
        except ValueError:pass
        print(f'{lower}~{upper} 사이의 숫자를 입력하세요.')


def main(argv=None):
    p=argparse.ArgumentParser(description='위도·경도를 입력해 재해 전/후 정사영상 한 쌍과 피해 마스크 생성')
    p.add_argument('--lat',type=float);p.add_argument('--lon',type=float);p.add_argument('--size',type=int,default=500)
    p.add_argument('--output',type=Path);p.add_argument('--seed',type=int);p.add_argument('--render-size',type=int,default=1024);p.add_argument('--samples',type=int,default=16)
    p.add_argument('--damage-percent',type=float,help='피해 가능한 저층 건물 중 피해 비율 0~100%%. 기본 80%%, 개수 반올림.')
    p.add_argument('--flight-height',type=float,metavar='M',help='촬영 중심 지면 기준 수직 원근 카메라 높이(m)')
    p.add_argument('--grade',choices=['random','minor','major','destroyed'],default='random')
    street=p.add_mutually_exclusive_group()
    street.add_argument('--street-config',type=Path,help='입력 좌표에 맞춰 작성한 거리 배치 JSON')
    street.add_argument('--map-data',type=Path,help=f'공공자료와 API 키 폴더, 기본 {DEFAULT_INPUTS}')
    street.add_argument('--buildings-only',action='store_true',help='건물과 지형만 생성')
    p.add_argument('--offline',action='store_true');a=p.parse_args(argv)
    try:
        lat=a.lat if a.lat is not None else input_coordinate('위도',33,39)
        lon=a.lon if a.lon is not None else input_coordinate('경도',124,132)
        percent=a.damage_percent if a.damage_percent is not None else input_damage_percent() if a.lat is None and a.lon is None else 80.
        generate_pair(lat,lon,size_m=a.size,output_dir=a.output,seed=a.seed,render_size=a.render_size,samples=a.samples,
                      grade=a.grade,offline=a.offline,damage_percent=percent,
                      street_config=read_json(a.street_config) if a.street_config else None,
                      map_data=None if a.street_config or a.buildings_only else (a.map_data or DEFAULT_INPUTS),
                      flight_height_m=a.flight_height)
    except (MapSourceError,VWorldKeyError,GisFailure) as exc:
        print(f'[API 경고] 생성 중단 · {exc}',file=sys.stderr,flush=True)
        return 1
    except (Exception,KeyboardInterrupt) as exc:print('생성 중단:',str(exc),file=sys.stderr);return 1
    return 0


if __name__=='__main__':raise SystemExit(main())
