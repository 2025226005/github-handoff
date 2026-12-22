"""Seeded building grade assignment and damage area sampling."""
import json,math,random
from decimal import Decimal,ROUND_HALF_UP
from functools import lru_cache
from pathlib import Path
from statistics import NormalDist, fmean, pstdev

DS=('DS01','DS02','DS03','DS04','DS07')
GRADES = ('minor', 'major', 'destroyed')
INDEPENDENT_DAMAGE_LAYOUT = {'method': 'independent_v1'}
LEGACY_SPATIAL_DAMAGE_LAYOUT = {'method': 'perlin_v1', 'cell_size_m': 60, 'spatial_weight': 0.60}
SPATIAL_DAMAGE_LAYOUT = {**LEGACY_SPATIAL_DAMAGE_LAYOUT, 'method': 'perlin_xbd_distance_v2',
                         'distance_reference': 'xbd_hurricane_train_shuffled_excess_v1'}
THRESHOLD_SPATIAL_DAMAGE_LAYOUT = {**SPATIAL_DAMAGE_LAYOUT, 'method': 'perlin_threshold_xbd_v3',
                                   'major_score_above_cutoff': .85, 'destroyed_score_above_cutoff': 1.35}
THRESHOLD_FIELD_ALTERNATIVES = ((45, .60), (90, .60), (60, .45), (60, .75))
LEGACY_CLADDING_PROFILE = 'cladding_v1'
PREVIOUS_CLADDING_PROFILE = 'cladding_v2'
PARTIAL_ROOF_CLADDING_PROFILE = 'cladding_v3'
CLADDING_PROFILE = 'cladding_v4'
PARTIAL_ROOF_CLADDING_PROFILES = (PARTIAL_ROOF_CLADDING_PROFILE, CLADDING_PROFILE)
CLADDING_PROFILES = (LEGACY_CLADDING_PROFILE, PREVIOUS_CLADDING_PROFILE, *PARTIAL_ROOF_CLADDING_PROFILES)
RESCUENET_PROFILE = 'rescuenet_normal_v1'
DAMAGE_CRITERIA = (*CLADDING_PROFILES, RESCUENET_PROFILE)
COLLAPSED_ROOF_RETAINED_RANGE = (15, 40)
ROOF_DAMAGE_NORMAL_RANGES = {'minor': (5, 35), 'major': (35, 70), 'destroyed': (70, 100)}


def cladding_targets(roof_pct, wall_pct, *, criteria=CLADDING_PROFILE):
    return {
        'DS01': roof_pct if roof_pct < 70 else 0,
        'DS02': 0,
        'DS03': (roof_pct if criteria in PARTIAL_ROOF_CLADDING_PROFILES else 100) if roof_pct >= 70 else 0,
        'DS04': 100 if criteria == CLADDING_PROFILE and roof_pct >= 70 else 0,
        'DS07': wall_pct,
    }


def validate_profile(profile):
    if set(profile['area_pct'])!=set(DS):raise ValueError('A damage profile must specify DS01/02/03/04/07')
    p=profile['area_pct']
    if any(not math.isfinite(v) or not 0<=v<=100 for v in p.values()):raise ValueError('Invalid damage area percent')
    schema = profile.get('criteria')
    if schema in CLADDING_PROFILES:
        roof_pct = profile['requested_roof_damage_pct']
        upper_ok = roof_pct < 100 if schema in PARTIAL_ROOF_CLADDING_PROFILES else roof_pct <= 100
        if not math.isfinite(roof_pct) or roof_pct < 0 or not upper_ok or p != cladding_targets(roof_pct, p['DS07'], criteria=schema):
            raise ValueError('Cladding targets do not match the requested roof and wall damage')
        if p['DS04'] == 100 and p['DS07'] != 0:
            raise ValueError('A fully removed wall cannot also receive cladding damage')
        if schema in PARTIAL_ROOF_CLADDING_PROFILES and (roof_pct >= 70) != ('collapsed_roof_retained_pct' in profile):
            raise ValueError('Partial roof collapse requires its retained roof percentage')
    elif schema == RESCUENET_PROFILE:
        debris = profile['debris_area_pct']
        if p['DS02'] or p['DS01'] + p['DS03'] > 100.000001 or p['DS04'] + p['DS07'] > 100.000001:
            raise ValueError('RescueNet damage exceeds source surface area')
        if not math.isfinite(debris) or debris < 0 or 'collapsed_roof_retained_pct' in profile:
            raise ValueError('Invalid RescueNet debris or collapse settings')
    elif schema is not None or p['DS01']+p['DS02']+p['DS03']>95.000001 or p['DS04']+p['DS07']>90.000001:
        raise ValueError('Unexpected criterion or disjoint surface budgets exceeded')
    if 'collapsed_roof_retained_pct' in profile:
        retained = profile['collapsed_roof_retained_pct']
        low, high = COLLAPSED_ROOF_RETAINED_RANGE
        if schema in PARTIAL_ROOF_CLADDING_PROFILES:
            valid = 0 < retained <= 30 and math.isclose(retained + roof_pct, 100, abs_tol=1e-8)
        else:
            valid = schema == PREVIOUS_CLADDING_PROFILE and (retained == 0 or low <= retained <= high)
        if not valid:
            raise ValueError('Invalid collapsed roof retention')
    if schema != RESCUENET_PROFILE:
        if not isinstance(profile['debris_count'],int) or not 1<=profile['debris_count']<=128:raise ValueError('Invalid debris count')
    if not math.isfinite(profile['layout_angle_rad']):raise ValueError('Invalid layout angle')
    if set(profile['roof_offsets'])!={'DS01','DS02','DS03'}:raise ValueError('Missing roof damage offsets')
    for pair in profile['roof_offsets'].values():
        if len(pair)!=2 or any(not math.isfinite(v) or abs(v)>.4 for v in pair):raise ValueError('Invalid damage position')

def validate_plan(plan):
    if not isinstance(plan,dict):raise ValueError('Damage plan must be a building-ID mapping')
    for ident,value in plan.items():
        if not isinstance(ident,str) or value['grade'] not in ['minor','major','destroyed']:raise ValueError('Invalid planned damage grade')
        profile = value['profile']
        validate_profile(profile)
        criteria = profile.get('criteria')
        if criteria in CLADDING_PROFILES:
            roof, wall = profile['requested_roof_damage_pct'], profile['area_pct']['DS07']
            lo_roof, hi_roof, lo_wall, hi_wall = cladding_ranges(value['grade'], criteria=criteria)
            roof_in_range = lo_roof <= roof < hi_roof if criteria in PARTIAL_ROOF_CLADDING_PROFILES else lo_roof <= roof <= hi_roof
            if not (roof_in_range and lo_wall <= wall <= hi_wall):
                raise ValueError('Cladding percentages outside their grade range')
            needs_retention = criteria != LEGACY_CLADDING_PROFILE and value['grade'] == 'destroyed'
            if ('collapsed_roof_retained_pct' in profile) != needs_retention:
                raise ValueError('Collapsed roof retention does not match the grade and criteria')


def cladding_ranges(grade, *, criteria=CLADDING_PROFILE):
    legacy = {'minor': (5,30,20,35), 'major': (35,100,40,100), 'destroyed': (0,0,0,0)}[grade]
    if criteria in PARTIAL_ROOF_CLADDING_PROFILES:
        return (*ROOF_DAMAGE_NORMAL_RANGES[grade], *legacy[2:])
    return legacy


def _sample_roof_damage(rng, low, high):
    mean, sigma = (low + high) / 2, (high - low) / 4
    while True:
        value = round(rng.gauss(mean, sigma), 2)
        if low <= value < high:
            return value


def sample_cladding(profile, grade, rng, *, criteria=CLADDING_PROFILE, collapse_rng=None):
    low_roof, high_roof, low_wall, high_wall = cladding_ranges(grade, criteria=criteria)
    if criteria in PARTIAL_ROOF_CLADDING_PROFILES:
        roof = _sample_roof_damage(rng, low_roof, high_roof)
    else:
        roof = round(rng.uniform(low_roof, high_roof), 2)
    wall = round(rng.uniform(low_wall, high_wall), 2)
    result = {**profile, 'criteria': criteria, 'requested_roof_damage_pct': roof,
              'area_pct': cladding_targets(roof, wall, criteria=criteria)}
    if criteria in PARTIAL_ROOF_CLADDING_PROFILES and grade == 'destroyed':
        result['collapsed_roof_retained_pct'] = round(100 - roof, 2)
    elif criteria == PREVIOUS_CLADDING_PROFILE and grade == 'destroyed':
        collapse_rng = collapse_rng or rng
        result['collapsed_roof_retained_pct'] = (
            round(collapse_rng.uniform(*COLLAPSED_ROOF_RETAINED_RANGE), 2) if collapse_rng.random() < .5 else 0)
    return result


@lru_cache(maxsize=1)
def rescuenet_distributions():
    path = Path(__file__).with_name('rescuenet_damage_distributions.json')
    return json.loads(path.read_text(encoding='utf-8'))


def _sample_rescuenet_fraction(stats, rng, limit=math.inf):
    if not stats['n']:
        return 0.
    low, high = stats['min'], min(stats['max'], limit)
    if high <= low or not stats['std']:
        return max(0., min(stats['mean'], high))
    distribution = NormalDist(stats['mean'], stats['std'])
    lower, upper = distribution.cdf(low), distribution.cdf(high)
    if lower == upper:
        return high
    probability = rng.uniform(lower, upper)
    probability = min(math.nextafter(1., 0.), max(math.nextafter(0., 1.), probability))
    return min(high, max(low, distribution.inv_cdf(probability)))


def sample_rescuenet(profile, grade, rng):
    data = rescuenet_distributions()
    stats = data['grades'][grade]
    area_pct = {'DS02': 0.}
    for opening, finish in (('DS03', 'DS01'), ('DS04', 'DS07')):
        loss = _sample_rescuenet_fraction(stats[opening], rng)
        area_pct[opening] = 100 * loss
        area_pct[finish] = 100 * _sample_rescuenet_fraction(stats[finish], rng, 1 - loss)
    return dict(criteria=RESCUENET_PROFILE, distribution_source=data['source'],
                distribution_sha256=data['sha256'], area_pct=area_pct,
                debris_area_pct=100 * _sample_rescuenet_fraction(stats['debris'], rng),
                layout_angle_rad=profile['layout_angle_rad'], roof_offsets=profile['roof_offsets'])

def make_profile(rng,grade):
    if grade=='minor':ranges=[(5,28),(0,8),(0,8),(0,5),(3,15)];debris=rng.randint(8,24)
    elif grade=='major':ranges=[(10,30),(3,15),(20,55),(10,35),(5,25)];debris=rng.randint(45,90)
    elif grade=='destroyed':ranges=[(0,0)]*5;debris=rng.randint(90,128)
    else:raise ValueError('Unknown damage grade')
    p={ds:round(rng.uniform(a,b),2) for ds,(a,b) in zip(DS,ranges)}
    p['DS02']=round(min(p['DS02'],max(0,95-p['DS01']-p['DS03'])),2)
    result=dict(area_pct=p,debris_count=debris,layout_angle_rad=rng.uniform(0,math.tau),
                roof_offsets={ds:[rng.uniform(-.3,.3),rng.uniform(-.3,.3)] for ds in ['DS01','DS02','DS03']})
    validate_profile(result);return result

def damage_count(total,percent):
    if not math.isfinite(percent) or not 0<=percent<=100:raise ValueError('피해 건물 비율은 0~100%여야 합니다.')
    return int((Decimal(total)*Decimal(str(percent))/100).quantize(Decimal('1'),rounding=ROUND_HALF_UP))


def selection_report(eligible_count,percent,plan,damage):
    applied=[d for d in damage if d['applied']];actual={d['building_id'] for d in applied};target=damage_count(eligible_count,percent)
    return dict(passed=len(plan)==target and len(applied)==len(actual)==target and actual==set(plan) and all(d['grade']==plan[d['building_id']]['grade'] for d in applied if d['building_id'] in plan),
        eligible_buildings=eligible_count,requested_percent=percent,target_buildings=target,applied_buildings=len(applied),
        actual_percent=100*len(applied)/eligible_count if eligible_count else 0,rounding='ROUND_HALF_UP of eligible_count * percent / 100',
        denominator='eligible low-rise buildings <=15m, area >=25m2, fully within image with 8m margin; optional original-only restriction')


def input_damage_percent():
    while True:
        try:
            raw=input('피해 건물 비율(0~100%, Enter=80): ').strip();percent=float(raw) if raw else 80.
            damage_count(1,percent);return percent
        except ValueError:print('0~100 사이의 숫자를 입력하세요.')


def _spatial_scores(ids, centers_m, seed, layout):
    rng = random.Random(f'{seed}/building_damage_layout')
    cell = layout['cell_size_m']
    origin_x, origin_y = rng.random(), rng.random()
    field_seed = rng.getrandbits(64)

    @lru_cache(maxsize=None)
    def gradient(x, y):
        angle = random.Random(f'{field_seed}/{x}/{y}').random() * math.tau
        return math.cos(angle), math.sin(angle)

    def fade(t):
        return t**3 * (t * (6*t - 15) + 10)

    def noise(x_m, y_m):
        x, y = origin_x + x_m / cell, origin_y + y_m / cell
        i, j = math.floor(x), math.floor(y)
        u, v = x - i, y - j
        smooth_u, smooth_v = fade(u), fade(v)

        def dot(dx, dy):
            gx, gy = gradient(i + dx, j + dy)
            return gx * (u - dx) + gy * (v - dy)

        top = (1 - smooth_u) * dot(0, 0) + smooth_u * dot(1, 0)
        bottom = (1 - smooth_u) * dot(0, 1) + smooth_u * dot(1, 1)
        return (1 - smooth_v) * top + smooth_v * bottom

    def standardize(values):
        mean, spread = fmean(values), pstdev(values)
        return [(value-mean)/spread for value in values] if spread else [0.0]*len(values)

    if set(ids) != set(centers_m):
        raise ValueError('Damage layout requires one center for each eligible building')
    field = standardize([noise(*centers_m[ident]) for ident in ids])
    individual = standardize([rng.random() for _ in ids])
    weight = layout['spatial_weight']
    return {ident: weight*near + (1-weight)*local for ident, near, local in zip(ids, field, individual)}


def _grades_from_cutoff(ids, scores, number, layout):
    selected = sorted(ids, key=scores.__getitem__, reverse=True)[:number]
    if not selected:
        return None, [0] * len(ids)
    cutoff = scores[selected[-1]]
    major = layout['major_score_above_cutoff']
    destroyed = layout['destroyed_score_above_cutoff']
    labels = {}
    for ident in selected:
        excess = scores[ident] - cutoff
        labels[ident] = 1 + (excess >= major) + (excess >= destroyed)
    return cutoff, [labels.get(ident, 0) for ident in ids]


def _threshold_assignment(ids, centers_m, seed, number, layout, report):
    from damage_spatial_calibration import select_xbd_perlin_field

    fields = [layout]
    if number and len(ids) > 1:
        fields += [{**layout, 'cell_size_m': cell, 'spatial_weight': weight}
                   for cell, weight in THRESHOLD_FIELD_ALTERNATIVES]
    candidates = [_grades_from_cutoff(ids, _spatial_scores(ids, centers_m, seed, field), number, layout)
                  for field in fields]
    chosen = select_xbd_perlin_field([centers_m[ident] for ident in ids],
                                   [labels for _, labels in candidates], report)
    cutoff, labels = candidates[chosen]
    if report is not None:
        report.update(selected_field={k: fields[chosen][k] for k in ('cell_size_m', 'spatial_weight')},
                      damage_score_cutoff=cutoff,
                      grade_score_offsets={'major': layout['major_score_above_cutoff'],
                                           'destroyed': layout['destroyed_score_above_cutoff']})
    return ((ident, GRADES[label - 1]) for ident, label in zip(ids, labels) if label)


def make_plan(identifiers,seed,damage_percent=None,*,centers_m=None,criteria=None,
              layout=LEGACY_SPATIAL_DAMAGE_LAYOUT,distance_report=None):
    rng=random.Random(seed);ids=sorted(identifiers)
    if criteria not in (None, *DAMAGE_CRITERIA):
        raise ValueError('Unexpected damage criteria')
    if layout not in (INDEPENDENT_DAMAGE_LAYOUT, LEGACY_SPATIAL_DAMAGE_LAYOUT, SPATIAL_DAMAGE_LAYOUT,
                      THRESHOLD_SPATIAL_DAMAGE_LAYOUT):
        raise ValueError('Unexpected damage layout')
    cladding_rng = random.Random(f'{seed}/cladding') if criteria in CLADDING_PROFILES else None
    rescuenet_rng = random.Random(f'{seed}/rescuenet') if criteria == RESCUENET_PROFILE else None
    collapse_rng = random.Random(f'{seed}/collapse') if criteria == PREVIOUS_CLADDING_PROFILE else None
    if not ids:raise ValueError('No eligible buildings')
    if damage_percent is None:number=max(1,math.ceil(len(ids)*rng.uniform(.2,.5)))
    else:number=damage_count(len(ids),damage_percent)

    def profile_for(grade):
        profile = make_profile(rng,grade)
        if cladding_rng is not None:
            profile = sample_cladding(profile,grade,cladding_rng,criteria=criteria,collapse_rng=collapse_rng)
        elif rescuenet_rng is not None:
            profile = sample_rescuenet(profile,grade,rescuenet_rng)
        return dict(grade=grade,profile=profile)

    if layout == THRESHOLD_SPATIAL_DAMAGE_LAYOUT:
        if centers_m is None:
            raise ValueError('Threshold damage layout requires building centers')
        assignment = _threshold_assignment(ids, centers_m, seed, number, layout, distance_report)
        plan = {ident: profile_for(grade) for ident, grade in assignment}
        validate_plan(plan)
        return plan

    chosen=rng.sample(ids,number);plan={}
    for ident in chosen:
        # Preserve the draw order for existing datasets when resumed.
        grade=rng.choices(GRADES,weights=[.35,.45,.20])[0]
        plan[ident]=profile_for(grade)
    if layout != INDEPENDENT_DAMAGE_LAYOUT and centers_m is not None and (plan or layout == SPATIAL_DAMAGE_LAYOUT):
        scores = _spatial_scores(ids, centers_m, seed, layout)
        ranked_buildings = sorted(ids, key=scores.__getitem__, reverse=True)
        # Keep the original draw of grade counts and profiles for this seed.
        ranked_damage = sorted(plan.values(), key=lambda item: GRADES.index(item['grade']), reverse=True)
        if layout == SPATIAL_DAMAGE_LAYOUT:
            from damage_spatial_calibration import fit_xbd_agreement
            labels = [1 + GRADES.index(item['grade']) for item in ranked_damage] + [0] * (len(ids) - number)
            fit_seed = random.Random(f'{seed}/distance_agreement').getrandbits(64)
            order = fit_xbd_agreement([centers_m[ident] for ident in ranked_buildings], labels, fit_seed, distance_report)
            plan = {ident: ranked_damage[index] for ident, index in zip(ranked_buildings, order) if index < number}
        else:
            plan = dict(zip(ranked_buildings, ranked_damage))
    validate_plan(plan);return plan
