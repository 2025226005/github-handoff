"""Coordinate -> bounded registry/VWorld region -> optional damage -> Blender/GLB.

This entry point does not start or remove the stops of any nationwide workers.
"""
import argparse,collections,json,math,subprocess,sys,time
from datetime import datetime
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from runtime import ROOT,write_json,read_json
from prepare_region import apply_register_dimensions,prepare,tint_building_ground
from make_map3d import find_blender
from road_building_conflicts import apply_road_building_check
from flight_camera import camera_under_building, validate_flight_height

def generate_region(latitude,longitude,size_m=500,output_dir=None,damage_grade='none',damage_fraction=.3,seed=20261118,
                    render_size=1200,samples=20,offline=False,no_render=False,*,damage_plan=None,dataset_mode=False,review_views=False,review_building_id=None,whole_building_masks=False,save_blend=False,street_config=None,street_plan=None,prepared_region=None,combined_masks=True,flight_height_m=None,render_timeout=None):
    if not all(math.isfinite(v) for v in [latitude,longitude,size_m,damage_fraction]):raise ValueError('Coordinates, size and fraction must be finite')
    if not 33<=latitude<=39 or not 124<=longitude<=132:raise ValueError('WGS84 coordinates must be in the supported Korean region')
    if not 40<=size_m<=1500 or size_m!=int(size_m):raise ValueError('Region width must be an integer from 40 to 1500m')
    if damage_grade not in ['none','minor','major','destroyed'] or not 0<=damage_fraction<=1:raise ValueError('Invalid damage settings')
    if not 256<=render_size<=4096 or not 1<=samples<=256:raise ValueError('Invalid render settings')
    if dataset_mode and no_render:raise ValueError('Dataset mode requires rendered images')
    validate_flight_height(flight_height_m,size_m)
    if street_config is not None and street_plan is not None:raise ValueError('Provide a street config or a prepared street plan')
    if damage_plan is not None:
        from damage_profiles import validate_plan
        validate_plan(damage_plan)
    out=Path(output_dir).resolve() if output_dir else ROOT/'outputs/regions'/f'{latitude:.6f}_{longitude:.6f}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    if out.exists() and any(out.iterdir()):raise ValueError('Output folder must be new or empty; existing results are preserved')
    out.mkdir(exist_ok=True,parents=True);started=time.monotonic();stage='prepare'
    def progress(phase,detail=None):write_json(out/'progress.json',dict(phase=phase,detail=detail,updated_local=datetime.now().isoformat()))
    try:
        print(f'생성 범위: {int(size_m):,}m × {int(size_m):,}m (입력 좌표 중심)',flush=True)
        print(f'저장 폴더: {out}',flush=True)
        progress(stage)
        if prepared_region is None:
            prepared,metrics=prepare(longitude,latitude,int(size_m),offline=offline)
            prepared=apply_road_building_check(prepared,street_config)
        else:
            prepared,metrics=prepared_region
        prepared=apply_register_dimensions(prepared)
        if prepared['origin_wgs84']!=[longitude,latitude] or prepared['extent_m']!=size_m:
            raise ValueError('Prepared region does not match requested coordinates and extent')
        if flight_height_m is not None and camera_under_building(prepared,flight_height_m):
            raise ValueError('촬영 중심이 카메라보다 높은 건물 안에 있습니다. 촬영 중심을 옮겨주세요.')
        if damage_plan is not None and set(damage_plan)-{b['building_id'] for b in prepared['buildings']}:raise ValueError('Damage plan refers to buildings outside this region or excluded by the road check')
        if 'road_building_conflicts' in prepared:
            write_json(out/'road_building_conflicts.json',prepared['road_building_conflicts'])
        counts=dict(collections.Counter(b['geometry_kind'] for b in prepared['buildings']))
        options=dict(damage_grade=damage_grade,damage_fraction=damage_fraction,seed=seed,render_size=render_size,samples=samples,no_render=no_render,
                     damage_plan=damage_plan,dataset_mode=dataset_mode,review_views=review_views,review_building_id=review_building_id,whole_building_masks=whole_building_masks,save_blend=save_blend,
                     combined_masks=whole_building_masks and combined_masks,flight_height_m=flight_height_m)
        if whole_building_masks:
            from severity_masks import PALETTE,UNDAMAGED_ID
            options['building_grade_palette']=PALETTE
            options['undamaged_building_id']=UNDAMAGED_ID
        plan=dict(prepared=prepared,options=options,output=str(out))
        if street_config is not None:
            sys.path.insert(0, str(HERE.parent / 'street_scene'))
            from prepare_streets import prepare_layers
            progress('prepare_streets')
            plan['streets']=prepare_layers(street_config,prepared)
        elif street_plan is not None:
            plan['streets']=street_plan
        if 'streets' not in plan or plan['streets'].get('aerial_ground'):
            plan['prepared']=tint_building_ground(prepared,out)
        write_json(out/'scene_plan.json',plan)
        write_json(out/'building_records.json',prepared['buildings'])
        print('REGION_READY',json.dumps(dict(buildings=len(prepared['buildings']),geometry=counts,cache=metrics),ensure_ascii=False),flush=True)
        stage='build_and_render';progress(stage)
        with (out/'blender.log').open('w',encoding='utf-8') as log:
            run=subprocess.run([find_blender(),'--background','-t','8','--python-exit-code','1','--python',str(HERE/'build_scene.py'),'--','--plan',str(out/'scene_plan.json')],stdout=log,stderr=subprocess.STDOUT,timeout=render_timeout)
        if run.returncode:raise RuntimeError('Blender building/rendering failed; see blender.log')
        stage='package';progress(stage)
        from package_region import package
        package(out,no_render=no_render,dataset_mode=dataset_mode)
        summary=dict(complete=True,latitude=latitude,longitude=longitude,size_m=size_m,building_records=len(prepared['buildings']),geometry_counts=counts,
                     texture_counts=dict(collections.Counter(b['texture_kind'] for b in prepared['buildings'])),cache=metrics,
                     roof_source_counts=dict(collections.Counter((b.get('roof_appearance') or {}).get('source','original_or_unmodified') for b in prepared['buildings'])),
                     roof_photo_quality_counts=dict(collections.Counter(b['roof_appearance']['quality'] for b in prepared['buildings'] if b.get('roof_appearance'))),
                     source_tile_errors=prepared['source_tile_errors'],original_model_lookup_complete=not prepared['source_tile_errors'],seconds=round(time.monotonic()-started,3),
                     nationwide_workers_started=False,damage_grade='per_building_plan' if damage_plan is not None else damage_grade,dataset_mode=dataset_mode,blender_saved=not dataset_mode or save_blend,output=str(out))
        write_json(out/'summary.json',summary);progress('complete');print('REGION_COMPLETE',json.dumps(summary,ensure_ascii=False),flush=True)
        location=f'생성 완료\n범위: {int(size_m):,}m × {int(size_m):,}m\n저장 폴더: {out}\n결과 화면: {out / "report.html"}\n'
        if not dataset_mode or save_blend:location+=f'Blender 모델: {out / "model.blend"}\n'
        (out/'저장위치.txt').write_text(location,encoding='utf-8')
        if not dataset_mode:
            recent=ROOT/'outputs/regions/최근_저장위치.txt';recent.parent.mkdir(parents=True,exist_ok=True);recent.write_text(location,encoding='utf-8')
        print('\n'+location,flush=True)
        return out
    except Exception as exc:
        write_json(out/'error_report.json',dict(complete=False,stage=stage,error_type=type(exc).__name__,message=str(exc)[:1000]))
        progress('failed',type(exc).__name__);print(f'실패한 실행의 로그 폴더: {out}',file=sys.stderr,flush=True);raise

def main():
    p=argparse.ArgumentParser(description='선택 지역만 대장·VWorld 연결, 3D 생성 및 선택적 피해 적용')
    p.add_argument('--lat',type=float);p.add_argument('--lon',type=float);p.add_argument('--size',type=int,default=500,help='정사각형 한 변의 길이(m), 기본 500m')
    p.add_argument('--output',type=Path);p.add_argument('--damage-grade',choices=['none','minor','major','destroyed'],default='none')
    p.add_argument('--damage-fraction',type=float,default=.3,help='건물 선택 확률 0~1. 표면 파손 면적 비율과 다릅니다.');p.add_argument('--seed',type=int,default=20261118)
    p.add_argument('--render-size',type=int,default=1200);p.add_argument('--samples',type=int,default=20)
    p.add_argument('--offline',action='store_true');p.add_argument('--no-render',action='store_true')
    a=p.parse_args()
    try:
        lat=a.lat if a.lat is not None else float(input('위도: '));lon=a.lon if a.lon is not None else float(input('경도: '))
        generate_region(lat,lon,a.size,a.output,a.damage_grade,a.damage_fraction,a.seed,a.render_size,a.samples,a.offline,a.no_render)
    except Exception as exc:
        print('생성 실패:',str(exc),file=sys.stderr);return 1
    return 0

if __name__=='__main__':raise SystemExit(main())
