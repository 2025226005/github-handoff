"""Focused batch/control regressions. Fixture RGBs are NOT generated 3D data."""
import inspect,io,json,math,random,sys
from collections import Counter
from contextlib import redirect_stdout,redirect_stderr
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
from runtime import ROOT,read_json,write_json,new_run_folder
import numpy as np
from PIL import Image
from shapely.geometry import box,mapping
import generate_dataset as batch
import generate_region as single
from sample_korea import KoreanLand,WaterScreen,passes_water,fraction_report
from dataset_registry import Registry,image_hash
from dataset_storage import safe_remove_tree,prune_source_cache
from damage_profiles import (CLADDING_PROFILE, LEGACY_CLADDING_PROFILE, PREVIOUS_CLADDING_PROFILE, RESCUENET_PROFILE,
                             PARTIAL_ROOF_CLADDING_PROFILE,
                             GRADES, SPATIAL_DAMAGE_LAYOUT, THRESHOLD_SPATIAL_DAMAGE_LAYOUT,
                             _spatial_scores, cladding_targets, make_plan, make_profile, sample_cladding,
                             validate_profile)

def run():
    base=ROOT/'log/region_builder_validation'/f'batch_fixture_{datetime.now():%Y%m%d_%H%M%S_%f}'
    base.mkdir(parents=True);out=base/'dataset'
    checks={}
    first_run=new_run_folder(base/'timestamp_checks')
    with patch('runtime.datetime') as clock:
        clock.now.return_value=datetime.strptime(first_run.name,'%Y_%m_%d_%H-%M')
        second_run=new_run_folder(first_run.parent)
    checks['timestamp_folder_collision_keeps_both_runs']=second_run.name==first_run.name+'_02' and first_run.is_dir()
    checks['single_region_default_500m']=inspect.signature(single.generate_region).parameters['size_m'].default==500
    for percent in [0,39,40,41,100]:
        labels=np.full((10,10),50,dtype='uint8');labels.ravel()[:percent]=80
        checks[f'water_threshold_{percent}']=passes_water(fraction_report(labels))==(percent<40)
    labels[0,0]=0;checks['unknown_not_treated_as_land']=not passes_water(fraction_report(labels))
    checks['repeatable_profiles']=make_plan(['a','b','c','d'],123)==make_plan(['a','b','c','d'],123)
    checks['different_seeds_vary_profiles']=make_plan(['a','b','c','d'],123)!=make_plan(['a','b','c','d'],124)
    centers = {str(i): (12 * (i % 12), 12 * (i // 12)) for i in range(96)}
    ids = list(centers)
    xy = np.array(list(centers.values()))
    distances = ((xy[:,None,:] - xy[None,:,:])**2).sum(axis=2).astype(float)
    np.fill_diagonal(distances, np.inf)
    neighbors = distances.argsort(axis=1)[:,:4]

    def grade_histogram(plan):
        return Counter(damage['grade'] for damage in plan.values())

    def agreement(plan):
        grades = np.array([plan.get(ident, {}).get('grade', 'undamaged') for ident in ids])
        return float((grades[:,None] == grades[neighbors]).mean())

    comparisons = []
    for seed in range(30):
        legacy = make_plan(ids, seed, 80)
        spatial = make_plan(ids, seed, 80, centers_m=centers)
        assert len(spatial) == 77 and grade_histogram(spatial) == grade_histogram(legacy)
        comparisons.append(agreement(spatial) - agreement(legacy))
    checks['spatial_plan_preserves_grade_counts'] = len(comparisons) == 30
    checks['spatial_plan_clusters_neighboring_grades'] = float(np.mean(comparisons)) > .08
    checks['spatial_plan_seed_and_building_order_repeatable'] = make_plan(ids,123,80,centers_m=centers)==make_plan(reversed(ids),123,80,centers_m=centers)
    checks['spatial_plan_zero_damage'] = make_plan(ids,123,0,centers_m=centers)=={}
    checks['spatial_plan_single_building'] = len(make_plan(['a'],123,100,centers_m={'a':(0,0)}))==1
    distance_report = {}
    calibrated = make_plan(ids,123,80,centers_m=centers,layout=SPATIAL_DAMAGE_LAYOUT,distance_report=distance_report)
    initial = make_plan(ids,123,80,centers_m=centers)
    checks['distance_fit_preserves_original_profiles'] = Counter(
        (d['grade'],json.dumps(d['profile'],sort_keys=True)) for d in calibrated.values()
    ) == Counter((d['grade'],json.dumps(d['profile'],sort_keys=True)) for d in initial.values())
    checks['distance_fit_is_repeatable'] = calibrated == make_plan(
        reversed(ids),123,80,centers_m=centers,layout=SPATIAL_DAMAGE_LAYOUT)
    calibrated_grades = np.array([calibrated.get(ident,{}).get('grade','undamaged') for ident in ids])
    row, column = np.triu_indices(len(ids),1)
    measured = []
    for band in distance_report['bands']:
        selected = (distances[row,column] >= band['min_m']**2) & (distances[row,column] < band['max_m_exclusive']**2)
        matching = calibrated_grades[row[selected]] == calibrated_grades[column[selected]]
        measured.append(int(selected.sum()) == band['pair_count'] and
                        abs(100 * matching.mean() - band['fitted_pct']) < .000051)
    checks['distance_fit_reports_observed_band_rates'] = bool(measured) and all(measured)
    def error_for(key):
        return sum(band['pair_count'] / (band['pair_count'] + 32) *
                   (band[key] - band['feasible_target_pct'])**2 for band in distance_report['bands'])
    checks['distance_fit_improves_spatial_agreement'] = error_for('fitted_pct') < error_for('initial_perlin_pct')
    checks['distance_fit_preserves_total_matching_pairs'] = abs(
        sum(band['pair_count'] * band['feasible_target_pct'] for band in distance_report['bands'])
        / (len(ids) * (len(ids) - 1) / 2) - distance_report['shuffled_expectation_pct']
    ) < .0001
    threshold_layout = THRESHOLD_SPATIAL_DAMAGE_LAYOUT
    threshold_histograms = set()
    cutoff_matches = []
    for seed in range(16):
        report = {}
        plan = make_plan(ids,seed,80,centers_m=centers,layout=threshold_layout,
                         criteria=CLADDING_PROFILE,distance_report=report)
        scores = _spatial_scores(sorted(ids), centers, seed, {**threshold_layout, **report['selected_field']})
        ranked = sorted(sorted(ids), key=scores.__getitem__, reverse=True)
        cutoff = scores[ranked[76]]
        labels = {ident: GRADES[sum(scores[ident]-cutoff >= report['grade_score_offsets'][grade]
                                   for grade in ('major','destroyed'))] for ident in ranked[:77]}
        cutoff_matches.append(cutoff == report['damage_score_cutoff']
                              and labels == {ident:d['grade'] for ident,d in plan.items()}
                              and report['grade_assignment_swaps'] == 0)
        threshold_histograms.add(tuple(sorted(grade_histogram(plan).items())))
    checks['threshold_keeps_damage_count_and_assigns_by_final_perlin_score'] = all(cutoff_matches)
    checks['threshold_grade_counts_emerge_from_the_field'] = len(threshold_histograms) > 4
    checks['threshold_plan_is_repeatable'] = plan == make_plan(
        reversed(ids),seed,80,centers_m=centers,layout=threshold_layout,criteria=CLADDING_PROFILE)
    checks['threshold_zero_and_full_damage_counts'] = (
        make_plan(ids,123,0,centers_m=centers,layout=threshold_layout) == {}
        and len(make_plan(ids,123,100,centers_m=centers,layout=threshold_layout)) == len(ids))
    threshold_grades = np.array([plan.get(ident,{}).get('grade','undamaged') for ident in ids])
    checks['threshold_reports_final_field_distance_agreement'] = bool(report['bands']) and all(
        int(selected.sum()) == band['pair_count'] and abs(
            100 * (threshold_grades[row[selected]] == threshold_grades[column[selected]]).mean()
            - band['fitted_pct']) < .000051
        for band in report['bands']
        for selected in [(distances[row,column] >= band['min_m']**2)
                         & (distances[row,column] < band['max_m_exclusive']**2)])
    checks['legacy_full_roof_removal_at_70_percent_is_preserved'] = (
        cladding_targets(69.99,40)['DS01']==69.99
        and cladding_targets(70,40,criteria=PREVIOUS_CLADDING_PROFILE)
        =={'DS01':0,'DS02':0,'DS03':100,'DS04':0,'DS07':40})
    new_plans = [make_plan(ids,seed,80,centers_m=centers,criteria=CLADDING_PROFILE) for seed in range(12)]
    checks['cladding_preserves_spatial_grade_assignment'] = all(
        {ident: damage['grade'] for ident,damage in plan.items()}
        == {ident: damage['grade'] for ident,damage in make_plan(ids,seed,80,centers_m=centers).items()}
        for seed,plan in enumerate(new_plans))
    rng = random.Random(31)
    for grade,low,high in [('minor',5,35),('major',35,70),('destroyed',70,100)]:
        base_profile = make_profile(rng,grade)
        profiles = [sample_cladding(base_profile,grade,rng) for _ in range(4000)]
        roofs = np.array([p['requested_roof_damage_pct'] for p in profiles])
        center = (low + high) / 2
        mid_band = (high - low) / 8
        checks[f'{grade}_roof_distribution_is_truncated_and_centered'] = (
            np.all((low <= roofs) & (roofs < high)) and abs(float(roofs.mean()) - center) < .35
            and float((np.abs(roofs - center) < mid_band).mean()) > .38)
        checks[f'{grade}_roof_samples_match_ds_targets'] = all(
            (0 < p['collapsed_roof_retained_pct'] <= 30
             and abs(p['collapsed_roof_retained_pct'] + p['area_pct']['DS03'] - 100) < 1e-8
             and p['area_pct']['DS03'] == p['requested_roof_damage_pct'])
            if grade == 'destroyed' else
            p['area_pct']['DS03'] == 0 and p['area_pct']['DS01'] == p['requested_roof_damage_pct']
            for p in profiles)
        checks[f'{grade}_wall_structure_target_matches_grade'] = all(
            p['area_pct']['DS04'] == (100 if grade == 'destroyed' else 0)
            for p in profiles)
    seeded_v1 = make_plan(ids,0,80,centers_m=centers,criteria=LEGACY_CLADDING_PROFILE)
    seeded_v2 = make_plan(ids,0,80,centers_m=centers,criteria=PREVIOUS_CLADDING_PROFILE)
    seeded_v3 = make_plan(ids,0,80,centers_m=centers,criteria=PARTIAL_ROOF_CLADDING_PROFILE)
    checks['v3_resume_preserves_roof_and_wall_targets'] = all(
        old['profile']['requested_roof_damage_pct'] == new_plans[0][ident]['profile']['requested_roof_damage_pct']
        and old['profile']['area_pct']['DS07'] == new_plans[0][ident]['profile']['area_pct']['DS07']
        and old['profile']['area_pct']['DS04'] == 0
        for ident,old in seeded_v3.items())
    checks['cladding_resume_supports_v1_profiles'] = all(
        'collapsed_roof_retained_pct' not in d['profile'] for d in seeded_v1.values())
    checks['collapse_variant_preserves_other_profile_targets'] = all(
        plan['profile']['area_pct']==seeded_v1[ident]['profile']['area_pct']
        for ident,plan in seeded_v2.items())
    old_retention = [d['profile']['collapsed_roof_retained_pct'] for d in seeded_v2.values() if d['grade']=='destroyed']
    checks['v2_resume_preserves_old_collapse_variants'] = 0 in old_retention and any(15<=v<=40 for v in old_retention)
    for grade in ['minor','major','destroyed']:
        for seed in range(200):validate_profile(make_profile(random.Random(seed),grade))
    checks['600_profiles_respect_disjoint_surface_budgets']=True
    real_country=KoreanLand(offline=True);coords=[real_country.point(i) for i in range(100)]
    from shapely.geometry import Point
    checks['sampled_centers_inside_Korea']=all(real_country.geometry.contains(Point(lon,lat)) for lon,lat in coords)
    checks['same_seed_same_center']=real_country.point(42)==real_country.point(42)
    from PIL.PngImagePlugin import PngInfo
    p1=base/'same_pixels_1.png';p2=base/'same_pixels_2.png';im=Image.new('RGB',(8,8),'red');im.save(p1)
    info=PngInfo();info.add_text('Test','different metadata');im.save(p2,pnginfo=info)
    checks['image_dedup_ignores_PNG_metadata']=batch.sha(p1)!=batch.sha(p2) and image_hash(p1)==image_hash(p2)
    (base/'TEST_ONLY.txt').write_text('Controller test fixture images only. NOT a 3D-generated dataset.\n',encoding='utf-8')
    class FixtureWater:
        def __init__(self,**kw):pass
        def close(self):pass
        def sample(self,lon,lat,size):
            p=out/'fixture_landcover.png';a=np.full((50,50),50,dtype='uint8');Image.fromarray(a).save(p)
            return dict(**fraction_report(a),label_image=str(p)),a
    def fixture_prepare(lon,lat,size,**kw):
        return dict(buildings=[dict(building_id='fixture',estimated_height_m=8,footprint=mapping(box(-5,-5,5,5)))],extent_m=size),{}
    calls=[];interrupted=[False]
    def fixture_generate(lat,lon,size,output_dir,**kw):
        calls.append((lat,lon));run=Path(output_dir);run.mkdir(parents=True)
        if len(calls)==4 and not interrupted[0]:
            interrupted[0]=True;(run/'partial.txt').write_text('interrupted',encoding='utf-8');raise KeyboardInterrupt()
        color=np.frombuffer(__import__('hashlib').sha256(f'{lat}/{lon}'.encode()).digest()[:3],dtype='uint8')
        before=np.full((16,16,3),color,dtype='uint8');after=before.copy();after[4:8,4:8]=(color.astype(int)+55)%256
        mask=np.zeros((16,16),dtype='uint8');mask[4:8,4:8]=3
        for name,a in [('before_ortho',before),('after_ortho',after),('damage_mask_ids_ortho',mask),('damage_mask_binary_ortho',(mask>0).astype('uint8')*255),('damage_overlay_ortho',after)]:Image.fromarray(a).save(run/(name+'.png'))
        grade=kw['damage_plan']['fixture']['grade'];code={'minor':1,'major':2,'destroyed':3}[grade]
        whole=np.zeros((16,16),dtype='uint8');whole[2:12,2:12]=code
        palette=np.array(batch.GRADE_PALETTE,dtype='uint8')
        for name,a in [('building_damage_mask_ids_ortho',whole),('building_damage_mask_binary_ortho',(whole>0).astype('uint8')*255),
                       ('building_damage_mask_color_ortho',palette[whole]),('building_damage_overlay_ortho',after)]:Image.fromarray(a).save(run/(name+'.png'))
        street = np.zeros_like(whole)
        street[0,0] = 255
        Image.fromarray(street).save(run/'street_damage_mask_raw_ortho.png')
        combined = whole.copy()
        combined[0,0] = 2
        Image.fromarray(combined).save(run/batch.COMBINED_IDS)
        Image.fromarray(np.array(batch.COMBINED_PALETTE,dtype='uint8')[combined]).save(run/batch.COMBINED_COLOR)
        write_json(run/batch.COMBINED_DEFINITION,dict(schema=batch.COMBINED_SCHEMA,
            pixels={str(i):int(np.count_nonzero(combined==i)) for i in batch.COMBINED_LABELS},
            object_pixels=dict.fromkeys(batch.OBJECT_CLASSES,1)))
        write_json(run/'scene_measurements.json',dict(applied_damage_buildings=1,views=dict(ortho=dict(resolution=[16,16],ortho_scale=size)),
            damage=[dict(building_id='fixture',applied=True,grade=grade)],source_snapshot={'fixture':True},
            street_damage=dict(count=1,objects=[dict(before=0,after=1)],orthophoto_mask='street_damage_mask.png'),
            streets=dict(source='test fixture'),
            whole_building_mask=dict(source_meshes_equal_before=True,labelled_buildings=1,undamaged_building_id=4)))
        write_json(run/'verification.json',dict(passed=True));write_json(run/'summary.json',dict(complete=True))
        write_json(run/'building_records.json',[dict(building_id='fixture',geometry_kind='fixture',texture_kind='fixture',registry_identity_status='fixture',height_source='fixture',estimated_height_m=8)])
        return run
    # Test control flow independently from the real renderer used by the smoke run.
    with (patch.object(batch,'WaterScreen',FixtureWater),patch.object(batch,'prepare',fixture_prepare),
          patch.object(batch,'generate_region',fixture_generate),patch.object(batch,'ROOT',out/'pointer_root'),
          patch.object(batch,'CACHE',base/'private_cache'),patch.object(batch,'road_archives',return_value=[base/'roads.zip']),
          patch.object(batch,'road_snapshot',return_value=[]),patch.object(batch,'RoadBoundaryIndex'),
          patch.object(batch,'facility_key_issue',return_value=None),
          patch.object(batch,'collect_signal_features',return_value=(
              dict(status='api_unavailable',api_issue='request_failed',error='Official endpoint returned HTTP 429',clipped_records=0),[])),
          patch.object(batch,'dataset_streets',return_value={})):
        with redirect_stdout(io.StringIO()),redirect_stderr(io.StringIO()) as stderr:
            try:batch.run_batch(out,count=10,size_m=500,seed=471,offline=True)
            except KeyboardInterrupt:pass
            state=read_json(out/'json/progress.json');checks['interrupt_saved_three_completed_pairs']=state['phase']=='interrupted' and len(state['accepted'])==3
            checks['signal_api_failure_warns_once_and_keeps_pairs']=(
                stderr.getvalue().count('[API 경고] 차량 신호등')==1 and 'HTTP 429' in stderr.getvalue() and
                all(read_json(out/pair['metadata'])['facility_api']['traffic_signal']['api_issue']=='request_failed'
                    for pair in state['accepted']))
            checks['new_batch_records_spatial_layout']=state['config']['damage_layout']==threshold_layout and all(
                read_json(out/pair['metadata'])['damage_layout']==threshold_layout for pair in state['accepted'])
            checks['new_batch_records_distance_fit_status']=all(
                read_json(out/pair['metadata'])['distance_agreement']['status']=='insufficient_grade_variation'
                for pair in state['accepted'])
            checks['new_batch_records_rescuenet_criteria']=state['config']['building_damage_criteria']==RESCUENET_PROFILE and all(
                read_json(out/pair['metadata'])['building_damage_criteria']==RESCUENET_PROFILE for pair in state['accepted'])
            first_hashes={str(p):batch.sha(p) for p in (out/'images/before').glob('*.png')}
            batch.run_batch(resume_dir=out,offline=True)
            checks['resume_did_not_rewrite_completed_pairs']=all(batch.sha(p)==h for p,h in first_hashes.items())
            checks['ten_pair_controller_verified']=read_json(out/'json/verification.json')['passed'] and len(list((out/'images/before').glob('*.png')))==10 and len(list((out/'images/after').glob('*.png')))==10
            checks['images_masks_metadata_separated']=all(
                pair['metadata'].startswith('json/pairs/') and pair['files']['mask_ids'].startswith('masks/')
                for pair in read_json(out/'json/manifest.json')['pairs'])
            checks['only_interrupted_scene_retried']=len(calls)==11
            checks['finished_work_files_removed']=not (out/'_scenes').exists() and not (out/'_scratch').exists()
            prior=len(calls);batch.run_batch(resume_dir=out,offline=True);checks['completed_resume_does_not_render']=len(calls)==prior
            second=batch.run_batch(count=1,size_m=500,seed=471,offline=True)
            state2=read_json(second/'json/progress.json')
            checks['default_run_in_timestamp_folder']=second.parent==batch.ROOT/'outputs' and all(
                (second/folder).is_dir() for folder in ('images','masks','json'))
            checks['previous_batch_regions_excluded']=len(state2['attempts'])>10 and all(r['status']=='rejected_region_overlap' for r in state2['attempts'][:10])
        with batch.batch_lock(out):
            try:
                with batch.batch_lock(out):pass
            except (RuntimeError,BlockingIOError):checks['concurrent_batch_locked']=True
            else:checks['concurrent_batch_locked']=False
    registry=Registry(base/'registry_checks')
    try:
        checks['region_reservation']=registry.claim(127,36,500,base/'owner_a',1,'same_image') is None
        checks['cross_process_geographic_duplicate']=registry.claim(127.001,36.001,500,base/'owner_b',1,'another_image')=='region_overlap'
        checks['image_hash_duplicate_at_another_location']=registry.claim(128,37,500,base/'owner_b',2,'same_image')=='duplicate_before_image'
        checks['own_reservation_resumable']=registry.claim(127,36,500,base/'owner_a',1,'same_image',state='complete') is None
    finally:registry.close()
    raw=base/'raw_cache_test';prune_source_cache(raw);tiles=raw/'.cache/map3d/tiles';tiles.mkdir(parents=True)
    for i in range(3):(tiles/f'{i}.jpg').write_bytes(b'x'*20)
    report=prune_source_cache(raw,limit=30);checks['raw_cache_size_bounded']=report['remaining_bytes']<=30 and report['removed_bytes']>=40
    keep=base/'must_keep';keep.mkdir();(keep/'file').write_text('preserve')
    try:safe_remove_tree(keep,out)
    except ValueError:checks['cleanup_refuses_path_outside_batch']=(keep/'file').is_file()
    else:checks['cleanup_refuses_path_outside_batch']=False
    report=dict(passed=all(checks.values()),checks=checks,
                mean_neighbor_grade_agreement_gain=round(float(np.mean(comparisons)),4),
                fixture_note='Controller fixtures are synthetic test pixels; real Blender validation is separate.')
    write_json(base.parent/'dataset_controller_verification.json',report);print(json.dumps(report,ensure_ascii=False));assert report['passed']

if __name__=='__main__':run()
