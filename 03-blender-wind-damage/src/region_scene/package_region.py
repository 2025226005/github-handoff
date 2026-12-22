"""Region provenance, masks and a compact offline review page."""
import collections,hashlib,html,json,math,struct
from pathlib import Path
from runtime import write_json,read_json
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps
from roof_imagery import export_review
from combined_masks import RAW as COMBINED_MASK_RAW, package_mask
from damage_profiles import CLADDING_PROFILES, PARTIAL_ROOF_CLADDING_PROFILES, PREVIOUS_CLADDING_PROFILE, RESCUENET_PROFILE

PALETTE=np.array([[0,0,0],[255,255,0],[255,0,255],[255,0,0],[0,0,255],[255,137,0],[0,255,255],[0,255,0]],dtype=np.uint8)

def comparison_labels(whole_building_mask):
    for name in ('malgun.ttf', 'NotoSansCJK-Regular.ttc', 'NanumGothic.ttf'):
        try:
            font = ImageFont.truetype(name, 35)
        except OSError:
            continue
        return (font, font.font_variant(size=26), '요청 지역 3D 생성 · 피해 전후와 마스크',
                ('피해 전', '피해 후', '건물 전체 피해 등급' if whole_building_mask else '피해 마스크'))
    return (ImageFont.load_default(size=35), ImageFont.load_default(size=26), 'Wind damage simulation',
            ('Before', 'After', 'Building damage grades' if whole_building_mask else 'Damage mask'))

def package(out,no_render=False,dataset_mode=False):
    out=Path(out);plan=read_json(out/'scene_plan.json');scene=read_json(out/'scene_measurements.json');prepared=plan['prepared']
    records=prepared['buildings'];checks={}
    checks['building_ids_unique']=len({r['building_id'] for r in records})==len(records)
    keys=[r['native']['source_model_key'] for r in records if 'native' in r]
    checks['original_models_not_duplicated']=len(keys)==len(set(keys))
    checks['original_geometry_unchanged_by_damage']=scene['original_source_geometry_unchanged']
    checks['source_positions_preserved_within_0_1mm']=all(c['position_error_m']<.0001 for c in scene['native_position_and_uv_checks'])
    checks['textured_source_UVs_preserved']=all(c['textured_uv_error']<1e-5 for c in scene['native_position_and_uv_checks'])
    checks['measured_damage_matches_requested_source_areas']=all(all(abs(d['realized_source_area_pct'][k]-v)<.002 for k,v in d['target_pct'].items()) for d in scene['damage'] if d['applied'])
    cladding=[d for d in scene['damage'] if d['applied'] and d['grade']!='destroyed'
              and (d.get('random_profile') or {}).get('criteria') in CLADDING_PROFILES]
    checks['cladding_matches_selected_wall_face']=all(
        abs(d['wall_face_damage']['realized_pct']-d['random_profile']['area_pct']['DS07'])<.002 for d in cladding)
    checks['roof_removal_switch_matches_requested_percent']=all(
        abs(d['source_roof_removal_pct']-d['random_profile']['area_pct']['DS03'])<.002
        for d in cladding)
    collapsed=[d for d in scene['damage'] if d['applied'] and d['grade']=='destroyed'
               and (d.get('random_profile') or {}).get('criteria') in (PREVIOUS_CLADDING_PROFILE, *PARTIAL_ROOF_CLADDING_PROFILES)]
    checks['collapsed_roof_retention_matches_profile']=all(
        abs(d['collapsed_roof_retained_pct']-d['random_profile']['collapsed_roof_retained_pct'])<.002
        and abs(d['collapsed_roof_retained_pct']+d['source_roof_removal_pct']-100)<.002
        for d in collapsed)
    checks['sampled_collapse_matches_partial_roof_loss']=all(
        0 < d['source_roof_removal_pct'] < 100
        and abs(d['source_roof_removal_pct']-d['random_profile']['requested_roof_damage_pct'])<.002
        for d in collapsed if d['random_profile']['criteria'] in PARTIAL_ROOF_CLADDING_PROFILES)
    checks['no_global_jobs_started']=prepared['nationwide_workers_started'] is False
    if plan['options'].get('save_blend'):
        artifact=read_json(out/'blender_artifact.json')
        checks['Blender_file_saved']=(out/'model.blend').is_file() and (out/'model.blend').stat().st_size>0
        checks['Blender_textures_packed']=artifact['all_file_images_packed']
        checks['Blender_has_before_after_scenes']={'01_BEFORE','02_AFTER'}.issubset(set(artifact['scenes']))
    for file in ([] if dataset_mode else ['model_before.glb','model_after.glb']):
        raw=(out/file).read_bytes();checks[file+'_valid_header']=raw[:4]==b'glTF' and struct.unpack_from('<I',raw,8)[0]==len(raw)
        n=struct.unpack_from('<I',raw,12)[0];gltf=json.loads(raw[20:20+n]);checks[file+'_images_embedded']=all('bufferView' in i for i in gltf.get('images',[]))
        checks[file+'_no_annotation_only_nodes']=not any('loss_reference' in n.get('name','') for n in gltf.get('nodes',[]))
    combined_enabled=bool(plan['options'].get('combined_masks'))
    counts={};visibility=[]
    if not no_render and scene.get('whole_building_mask'):
        from severity_masks import package_masks
        checks['whole_building_grade_masks_valid']=package_masks(out,scene)['passed']
        if combined_enabled and 'ortho' in scene['views']:
            combined=package_mask(out)
            checks['combined_mask_aligned']=sum(combined['pixels'].values())==math.prod(scene['views']['ortho']['resolution'])
    if not no_render:
        codes=np.array([0,1,2,3,4,5,7] if combined_enabled else list(range(8)),dtype=np.uint8)
        render_palette=PALETTE[codes].astype(np.int32)
        for view in scene['views']:
            after=np.array(Image.open(out/f'after_{view}.png').convert('RGB'));before=np.array(Image.open(out/f'before_{view}.png').convert('RGB'))
            raw=np.array(Image.open(out/f'mask_raw_{view}.png').convert('RGB'),dtype=np.int32);ids=np.zeros(raw.shape[:2],dtype=np.uint8)
            for row in range(0,len(raw),96):
                delta=raw[row:row+96,:,None,:]-render_palette;ids[row:row+96]=codes[(delta*delta).sum(3).argmin(2)]
            Image.fromarray(ids).save(out/f'damage_mask_ids_{view}.png');Image.fromarray(PALETTE[ids]).save(out/f'damage_mask_color_{view}.png')
            Image.fromarray((ids>0).astype(np.uint8)*255).save(out/f'damage_mask_binary_{view}.png')
            overlay=after.copy();sel=ids>0;overlay[sel]=(.52*after[sel]+.48*PALETTE[ids[sel]]).astype(np.uint8);Image.fromarray(overlay).save(out/f'damage_overlay_{view}.png')
            counts[view]={str(i):int((ids==i).sum()) for i in range(8)}
            checks[view+'_aligned_dimensions']=before.shape==after.shape==raw.shape
            checks[view+'_RGB_nonblank']=float(after.std())>8
            if view=='ortho':
                extent=prepared['extent_m'];height,width=ids.shape
                perspective=scene['views'][view].get('projection')=='perspective'
                difference=np.max(np.abs(after.astype('int16')-before.astype('int16')),axis=2)>8
                for damage in scene['damage']:
                    if not damage['applied'] or not damage.get('roof_projection_xy_m'):continue
                    footprint=Image.new('L',(width,height),0);fd=ImageDraw.Draw(footprint)
                    if perspective:
                        for polygon in damage['roof_projection_uv']:
                            fd.polygon([(u*width,(1-v)*height) for u,v in polygon],fill=255)
                    else:
                        for polygon in damage['roof_projection_xy_m']:
                            fd.polygon([((x/extent+.5)*width,(.5-y/extent)*height) for x,y in polygon],fill=255)
                    inside=np.array(footprint)>0
                    source_areas = (damage.get('random_profile') or {}).get('criteria') == RESCUENET_PROFILE
                    expected=[5] if damage['grade']=='destroyed' and not source_areas else [int(k[-1]) for k,v in damage['target_pct'].items() if v>0 and k in ['DS01','DS02','DS03']]
                    pixels=int((inside&np.isin(ids,expected)).sum());changed=int((inside&difference).sum())
                    visibility.append(dict(building_id=damage['building_id'],grade=damage['grade'],roof_damage_pixels=pixels,changed_RGB_pixels=changed,passed=pixels>=4 and changed>=4))
        checks['damage_mask_presence_matches_scene']=any(counts[v][str(i)]>0 for v in counts for i in range(1,8)) if scene['applied_damage_buildings'] else all(sum(c[str(i)] for i in range(1,8))==0 for c in counts.values())
        if combined_enabled:
            checks['debris_excluded_from_damage_types']=all(c['6']==0 for c in counts.values())
        view='oblique' if 'oblique' in scene['views'] else 'ortho'
        board=Image.new('RGB',(2160,900),'#edf2f5');draw=ImageDraw.Draw(board)
        header_font, label_font, header, labels = comparison_labels(scene.get('whole_building_mask'))
        draw.text((25,16),header,font=header_font,fill='#193a4d')
        overlay_prefix='building_damage_overlay' if scene.get('whole_building_mask') else 'damage_overlay'
        for i,(prefix,title) in enumerate(zip(('before','after',overlay_prefix),labels)):
            x=20+i*720;draw.text((x+8,80),title,font=label_font,fill='#193a4d');image=Image.open(out/f'{prefix}_{view}.png').convert('RGB');fit=ImageOps.contain(image,(700,700),Image.Resampling.LANCZOS);board.paste(fit,(x+(700-fit.width)//2,130))
        board.save(out/'comparison.png')
    has_roof_review=export_review(prepared,out) if not dataset_mode else False
    compact=[]
    for r in records:
        props=r['properties'];donor=(r.get('borrowed_appearance') or {}).get('donor')
        compact.append(dict(id=r['building_id'],name=props.get('bldNm') or '',dong=props.get('dongNm') or '',
                            registry_pk=r.get('register_pk'),registry_status=r['registry_identity_status'],
                            use=props.get('mainPurpsCdNm') or props.get('usability') or '미확인',
                            roof=props.get('roofCdNm') or '미확인',geometry=r['geometry_kind'],texture=r['texture_kind'],
                            height_source=r.get('effective_height_source','vworld_original' if r['geometry_kind']=='vworld_original' else r['height_source']),
                            height_m=r.get('model_vertical_extent_m',r['estimated_height_m']),
                            dimensions=r.get('building_dimensions'),
                            donor=donor['model_key'] if donor else None,purpose_relaxed=donor.get('purpose_relaxed') if donor else None,
                            roof_source=(r.get('roof_appearance') or {}).get('source','original_or_unmodified'),
                            roof_photo_quality=(r.get('roof_appearance') or {}).get('quality'),
                            roof_photo_quality_label=(r.get('roof_appearance') or {}).get('quality_label')))
    debris_label='6 unused (debris is background)' if combined_enabled else '6 debris'
    write_json(out/'building_index.json',compact);write_json(out/'mask_definition.json',dict(ids=f'0 unchanged/background; 1 roof cover; 2 folded sheet; 3 roof through-loss; 4 wall loss; 5 collapse; {debris_label}; 7 facade finish',
        note='DS IDs differ from original RescueNet grade IDs. Removed surfaces are references in the annotation scene only.',palette=PALETTE.tolist()))
    checks['core_geometry_and_images_pass']=all(checks.values())
    write_json(out/'quality_verification.json',dict(passed=all(r['passed'] for r in visibility),buildings=visibility,
        criterion='Each damaged building needs >=4 projected roof-loss/cover/fold pixels and >=4 changed RGB pixels in the orthophoto. Counts are a visibility check, not physical loss area.',
        mask_semantics=('DS03 and DS05 include removed source surface references. Other nonzero IDs mark changed visible '
                        + ('building surfaces.' if combined_enabled else 'surfaces and debris.'))))
    write_json(out/'verification.json',dict(passed=all(checks.values()),checks=checks,mask_pixels=counts))
    assert all(checks.values()),checks
    geometry=collections.Counter(r['geometry_kind'] for r in records);textures=collections.Counter(r['texture_kind'] for r in records)
    payload=json.dumps(dict(buildings=compact,geometry=geometry,textures=textures),ensure_ascii=False).replace('<','\\u003c')
    preview='' if no_render else '<div class="images"><figure><figcaption>피해 전</figcaption><img id="before" src="before_oblique.png"></figure><figure><figcaption>피해 후</figcaption><img id="after" src="after_oblique.png"></figure><figure><figcaption>피해 표시</figcaption><img id="overlay" src="damage_overlay_oblique.png"></figure></div>'
    if dataset_mode:preview=preview.replace('_oblique.png','_ortho.png')
    roof_review=''
    if has_roof_review:
        review=read_json(out/'roof_review.json')
        cards=[]
        for r in review['buildings']:
            a=r['review'];reasons=' / '.join(a['reasons']) or '기초 영상 검사 통과 · 실제 지붕 일치는 미확인'
            cards.append('<figure><figcaption>'+str(r['number'])+'. '+html.escape(a['quality_label'])+'</figcaption><img loading="lazy" src="'+r['preview']+'"><p>'+html.escape(r['building_id'])+'<br>'+html.escape(reasons)+'</p></figure>')
        roof_review='<h2>지붕 사진 확인</h2><p>윤곽과 사진을 겹쳐 위치를 확인하세요. 녹색: 기초 검사 통과 / 주황: 검토 필요 / 빨강: 사용 불가. 검토 필요 사진은 유지하고, 사용 불가이면 대장 재질에 따른 단순 재질을 사용합니다. 원본 텍스처가 있는 면은 그대로 유지합니다.</p><div class="note">'+html.escape(review['limitation'])+'</div><p><a href="roof_review.json">지붕별 판정·수치 JSON</a> · <a href="roof_aerial_source.png">원본 항공사진</a></p><figure style="max-width:850px"><img src="roof_review_overview.png"><figcaption>항공사진 + 지붕에 사용할 건물 윤곽 · 번호별 상세는 아래</figcaption></figure><div class="images">'+''.join(cards)+'</div>'
    views=''.join(f'<button data-view="{html.escape(view)}">'+{'ortho':'정사영상','oblique':'지역 사선','detail':'피해 건물 사선 확대','detail_ortho':'피해 건물 정사 확대'}[view]+'</button>' for view in scene['views'])
    page='''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>지역 건물 생성 결과</title><style>
*{box-sizing:border-box}body{margin:0;background:#edf2f5;color:#203849;font:15px/1.6 system-ui,"Malgun Gothic",sans-serif}main{max-width:1560px;margin:auto;padding:25px}h1{margin:0;font-size:27px}h2{font-size:20px}.cards{display:flex;gap:14px;flex-wrap:wrap;margin:20px 0}.card{padding:13px 20px;background:white;border:1px solid #cedce5;border-radius:8px}.card b{font-size:25px}.images{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}figure{margin:0;background:white;padding:10px;border-radius:8px}figcaption{font-weight:600}img{width:100%;height:auto}button,input,select{padding:8px 12px;font:inherit;border:1px solid #a7bac7;background:white;border-radius:5px;max-width:100%}button{cursor:pointer}a{color:#165f8b}.controls{display:flex;gap:9px;flex-wrap:wrap;margin:18px 0}.table{overflow:auto;max-height:530px;background:white}table{width:100%;border-collapse:collapse;font-size:13px}th,td{padding:9px;text-align:left;border-bottom:1px solid #dbe3e9;overflow-wrap:anywhere}th{position:sticky;top:0;background:#e9f0f5}.note{padding:13px;background:#fff7df;border-left:4px solid #b88321;margin:16px 0}.muted{color:#546d7c}@media(max-width:900px){.images{grid-template-columns:1fr}main{padding:14px}}
</style><main><h1>요청 지역 건물 · 대장·VWorld 연결 결과</h1><p class="muted">__LOCATION__</p><div class="cards"><div class="card">대상 건물 기록<br><b>__COUNT__</b></div><div class="card">VWorld 원본 형상<br><b>__ORIGINAL__</b></div><div class="card">윤곽 기반 보완<br><b>__FALLBACK__</b></div><div class="card">피해 적용<br><b>__DAMAGE__</b></div></div><p><a href="model.blend">Blender 모델</a> · <a href="model_before.glb">피해 전 GLB</a> · <a href="model_after.glb">피해 후 GLB</a> · <a href="building_records.json">건물별 출처·대장 JSON</a> · <a href="README.md">설명</a></p><div class="note">원본 모델을 우선 사용하고, 연결이 불확실하거나 부족한 건물은 실제 지도 윤곽과 대장/층수 정보로 보완했습니다. 빌려온 외관과 추정 지붕·층수·지형은 실제 촬영 텍스처·측량 결과와 구분해 기록했습니다. 대장 및 원본 모델의 자동 연결은 검토 후보입니다.</div><div class="controls">__VIEWS__</div>__PREVIEW__<h2>건물별 생성 출처</h2><div class="controls"><select id="geometry"><option value="all">전체 형상</option><option value="vworld_original">VWorld 원본</option><option value="footprint_extrusion">윤곽 기반 보완</option></select><input id="query" placeholder="건물명·관리번호·용도 검색"><span id="count"></span></div><div class="table"><table><thead><tr><th>건물 / 대장</th><th>용도</th><th>형상</th><th>외관</th><th>높이 기준</th></tr></thead><tbody id="rows"></tbody></table></div><p class="muted">전국 수집·매칭 작업은 시작하지 않았습니다. 같은 지역의 다음 호출은 저장된 지역 계획과 이미지 캐시를 재사용합니다.</p></main><script id="data" type="application/json">__DATA__</script><script>
const D=JSON.parse(document.getElementById('data').textContent),$=x=>document.querySelector(x),esc=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const gn={vworld_original:'VWorld 원본',footprint_extrusion:'실제 윤곽으로 보완',no_above_ground_fallback_generated:'지상 형상 미생성'},tn={vworld_original_atlas:'원본 텍스처',vworld_original_plus_borrowed:'원본＋일부 유사 외관',vworld_original_atlas_with_untextured_parts:'원본＋미텍스처 면',borrowed_rectified_surfaces:'유사 건물 외관 재사용',untextured_neutral_fallback:'중립 재질',not_applicable:'미적용'},hn={vworld_original:'원본 모델 높이',register_recorded:'대장 기재 높이',GIS_attribute:'지도 속성 높이',floor_count_times_3_1m_assumption:'층수 × 3.1m 추정',one_floor_assumption:'1층 가정'};
function render(){const q=$('#query').value.toLowerCase(),g=$('#geometry').value,rows=D.buildings.filter(r=>(g==='all'||r.geometry===g)&&JSON.stringify(r).toLowerCase().includes(q));$('#count').textContent=rows.length+'개';$('#rows').innerHTML=rows.map(r=>`<tr><td>${esc(r.name)} ${esc(r.dong)}<br>${esc(r.id)}<br>${esc(r.registry_pk||'대장 연결 미확정')}</td><td>${esc(r.use)}</td><td>${esc(gn[r.geometry]||r.geometry)}</td><td>${esc(tn[r.texture]||r.texture)}${r.purpose_relaxed?'<br>용도 일치 후보 부족 · 조건 완화':''}</td><td>${esc(hn[r.height_source]||r.height_source)}<br>${r.height_m.toFixed(1)}m</td></tr>`).join('');}
$('#geometry').onchange=render;$('#query').oninput=render;document.querySelectorAll('[data-view]').forEach(b=>b.onclick=()=>{for(const [id,prefix] of [['before','before'],['after','after'],['overlay','damage_overlay']]){const image=$('#'+id);if(image)image.src=prefix+'_'+b.dataset.view+'.png';}});render();
</script></html>'''
    replacements={'LOCATION':f'위도 {prepared["origin_wgs84"][1]} · 경도 {prepared["origin_wgs84"][0]} / 폭 {prepared["extent_m"]}m',
        'COUNT':len(records),'ORIGINAL':geometry['vworld_original'],'FALLBACK':geometry['footprint_extrusion'],'DAMAGE':scene['applied_damage_buildings'],
        'VIEWS':views,'PREVIEW':preview+roof_review,'DATA':payload}
    for k,v in replacements.items():page=page.replace('__'+k+'__',str(v))
    if dataset_mode:page=page.replace('<a href="model.blend">Blender 모델</a> · <a href="model_before.glb">피해 전 GLB</a> · <a href="model_after.glb">피해 후 GLB</a> · ','')
    if plan['options'].get('save_blend'):page=page.replace('<a href="building_records.json">','<a href="model.blend">전후 Blender 파일</a> · <a href="building_records.json">')
    if scene.get('whole_building_mask'):
        page=page.replace('damage_overlay','building_damage_overlay').replace('<h2>건물별 생성 출처</h2>','<p>건물 전체 등급: 1=마이너 피해(노랑), 2=메이저 피해(주황), 3=완전 파괴(빨강). 결손/붕괴 전 형상의 보이는 영역을 칠합니다. <a href="building_mask_definition.json">마스크 정의</a></p><h2>건물별 생성 출처</h2>')
    (out/'report.html').write_text(page,encoding='utf-8')
    (out/'README.md').write_text('''# 지역별 대장·VWorld 통합 모델

`model.blend`의 01_BEFORE, 02_AFTER, 03_DAMAGE_MASK 장면을 선택해 볼 수 있습니다. GLB 두 개는 텍스처 내장 독립 모델입니다. `building_records.json`에 모든 건물의 원본/보완 여부·대장 연결 상태·원본 타일 URL과 batch·높이 사용 근거·외관을 빌려온 건물을 기록했습니다.

원본은 형상과 실제 UV를 우선 사용합니다. 원본이 없거나 유일하게 연결되지 않으면 지도 건물 윤곽을 그대로 유지하고 대장의 양수 높이, 유효 GIS 높이, 층수×3.1m, 최종 1층 가정 순으로 높이를 정합니다. 음수 높이는 절댓값으로 바꾸지 않습니다. 지하 전용 대장 후보에 지상 원본이 없으면 지상 보완 형상을 만들지 않습니다. 원본 모델이 있는 경우 지형에 맞추는 수직 이동만 적용하며 대장 높이로 원본을 늘리거나 줄이지 않습니다. 보완 지붕은 별도 형상 정보가 없어 평지붕 가정입니다.

텍스처가 부족한 외벽은 기존 자동 대장 매칭 후보에서 용도·지붕 재료·높이·평면 면적/비율·구조가 가까운 건물을 찾아 정면 보정해 재사용합니다. 목표 건물의 윤곽은 복사하지 않습니다. 후보가 부족해 용도 조건을 완화하거나 중립 재질로 대체한 경우 기록에 표시합니다. 빌려온 외벽은 해당 건물의 실제 외관이 아닙니다.

보완 지붕과 원본 중 텍스처 없는 지붕 면은 해당 위치의 가공 전 항공사진을 XY 좌표로 투영하며 다른 건물 지붕 사진을 반복하지 않습니다. 건물 범위 내 표본 픽셀 수·영상 범위·어두움·녹색 계열·선명도·높이 위험을 기초 검사해 사용 가능/검토 필요/사용 불가로 기록합니다. 검토 필요 사진도 유지하며, 사용 불가 사진만 대장 지붕 재질별 단순 색상으로 대체합니다. 기초 검사 통과는 실제 지붕 일치 보증이 아닙니다. 촬영 시점·가림·윤곽 일치는 자동 검증하지 않았으며, 어두움과 녹색은 그림자/수목 판정이 아닙니다. `roof_review.json`, 원본 사진, 윤곽 마스크와 미리보기를 확인하세요. 원본 텍스처 있는 면은 변경하지 않습니다. 사진 투영은 옥탑/설비의 입체 복원이 아닙니다.

지형과 항공 배경은 기존 생성기의 VWorld 지도 및 Copernicus DSM 함수를 재사용했습니다. DSM은 측량 DTM이 아니며, 건물별 낮은 주변 지형값으로 수직 정렬합니다. 건물 밑의 기존 사진 지붕은 인페인팅하고 DSM 건물 돌출도 완화해 파괴 후에도 원래 지붕 사진이 남지 않도록 했습니다. 이 부분은 합성 보완이며 기존 영상의 그림자 등은 남을 수 있습니다.

피해는 선택된 15m 이하 저층 건물에 기존 면적 제어 규칙을 적용합니다. 금속 판재 지붕으로 확인되지 않으면 DS02 판재 접힘은 적용하지 않습니다. 바탕층·내부·골조는 추정 보완이며, 풍속·구조 파괴 해석 또는 공식 RescueNet 정량 등급 기준은 아닙니다. DS 마스크 0~7은 원본 데이터셋의 피해 등급 ID와 다릅니다. 결손 참조면은 마스크 장면에만 있으며 물리 GLB에는 포함하지 않았습니다.

범위: 다운로드된 LoD4 카탈로그와 기존에 확보한 LoD1 원본을 조회합니다. 전국 모든 LoD1 제공 건물을 검색했다고 보장하지 않습니다. 원본 미연결은 VWorld에 모델이 없다는 확정 판정이 아닙니다. 자동 연결 후보는 별도 검토가 필요합니다.

출처: VWorld 건물 지도/3D 타일/항공 영상, 사용자 확보 국토교통부 건축물대장 2026-09.
Produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.
''',encoding='utf-8')
    if dataset_mode:
        with (out/'README.md').open('a',encoding='utf-8') as f:f.write('\n이번 실행은 데이터셋 모드입니다. 정사영상·피해 마스크와 출처 기록만 생성하며 Blender/GLB와 사선 영상은 저장하지 않습니다.\n')
    if 'combined_mask_aligned' in checks:
        (out/COMBINED_MASK_RAW).unlink()
    print('REGION_PACKAGE_VERIFIED',json.dumps(checks),flush=True)
