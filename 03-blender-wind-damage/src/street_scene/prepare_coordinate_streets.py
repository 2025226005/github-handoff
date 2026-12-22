"""Build a street plan for any supported WGS84 coordinate crop."""

from collections import defaultdict
import math
import random

import numpy as np
from shapely import transform, union_all
from shapely.geometry import LineString, Point, box, shape
from shapely.ops import nearest_points, polygonize

from parking_occupancy import plan_parking
from prepare_aerial_refinements import crossing_paint
from prepare_dataset_streets import choose_road_damage, compass_heading, dataset_streets, street_surfaces, water_area
from prepare_streets import surface_triangles
from prepare_traffic import lengthwise_footprint
from runtime import CACHE, projection, scale
from sample_korea import WaterScreen
from signal_placement import vehicle_signals


def positive_number(value, fallback):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return fallback
    return value if math.isfinite(value) and value > 0 else fallback


def project_features(prepared, data):
    project = projection(*prepared['origin_wgs84'])
    layers = defaultdict(list)
    for row in data['features']:
        props = row['properties']
        geom = transform(shape(row['geometry']), project, interleaved=False)
        layers[props['layer']].append((geom, props, row['geometry']['coordinates']))
    return layers


def coastal_water(lines, view, prepared, offline):
    if not lines:
        return union_all([]), 'outside_crop'
    coast = [g.intersection(view) for g, _, _ in lines]
    faces = list(polygonize(union_all([view.boundary, *coast], grid_size=.001)))
    size = prepared['extent_m']
    screen = WaterScreen(offline=offline, cache=CACHE/'sampling/worldcover')
    try:
        _, labels = screen.sample(*prepared['origin_wgs84'], size)
    except (ValueError, RuntimeError, OSError):
        return union_all([]), 'coastline_reference_only_water_side_unverified'
    finally:
        screen.close()
    evidence = water_area(labels, size)
    if len(faces) <= 1:
        return evidence, 'worldcover_water_with_coastline_reference'
    return union_all([face for face in faces if face.intersection(evidence).area > .5 * face.area]), 'surveyed_coast_worldcover_water_side'


def crosswalk_objects(rows, road, verge, view):
    markings, signals, confirmed, audit = [], [], [], []
    inner = road.buffer(-.6)
    if inner.is_empty:
        return markings, signals, confirmed, audit
    for source, props, coordinates in rows:
        if road.distance(source) > 12:
            continue
        anchor = nearest_points(inner, source)[0]
        if any(anchor.distance(point) < 3 for point in confirmed):
            continue
        edge = nearest_points(road.boundary, anchor)[0]
        heading = compass_heading(anchor, edge)
        length = min(45, max(6, positive_number(props.get('length_m'), 24)))
        dx, dy = length * math.cos(heading), length * math.sin(heading)
        axis = LineString([(anchor.x-dx, anchor.y-dy), (anchor.x+dx, anchor.y+dy)])
        section = axis.intersection(road)
        segments = [g for g in getattr(section, 'geoms', [section])
                    if g.geom_type == 'LineString' and not g.is_empty and g.distance(anchor) < .001]
        if not segments:
            continue
        width = min(6, max(1.5, positive_number(props.get('width_m'), 3)))
        paint = crossing_paint(segments[0], road, stripe_depth=width / 2)
        if paint.is_empty:
            continue
        markings.append(paint)
        confirmed.append(anchor)
        audit.append(dict(id=props.get('id'), source_wgs84=coordinates, anchor_xy_m=[anchor.x,anchor.y],
                          correction_m=anchor.distance(source)))
        candidates = verge.intersection(edge.buffer(4)).intersection(view.buffer(-.5))
        if candidates.is_empty or str(props.get('pedestrian_signal')).strip().upper() not in {'Y', '1', '예', '유'}:
            continue
        pole = nearest_points(candidates, edge)[0]
        if any(pole.distance(Point(row['xy_m'])) < 4 for row in signals):
            continue
        toward = compass_heading(pole, anchor)
        signals.append(dict(id=f'SIGNAL_CROSSWALK_{len(signals)+1:03d}', xy_m=[pole.x,pole.y],
                            arm_heading_rad=toward, face_heading_rad=toward+math.pi/2,
                            arm_length_m=2.2, aspect='red', surface='DSM',
                            placement='pedestrian signal presence from official crosswalk; pole location estimated',
                            crosswalk_id=props.get('id'), pedestrian=True))
    return markings, signals, confirmed, audit


def tree_objects(rows, road, verge, buildings, water, view, origin, rng):
    trees, audit = [], []
    forbidden = buildings.buffer(.3).union(water)
    roadside = verge.buffer(-.24).difference(forbidden).intersection(view.buffer(-.1))
    lon, lat = origin
    kx, ky = scale(lat)
    for position, props, coord in rows:
        original = position
        if not view.buffer(-.1).covers(position) or forbidden.covers(position):
            audit.append(dict(source_wgs84=coord, id=props['tree_number'], reason='ground_conflict_or_crop_edge'))
            continue
        if road.covers(position):
            if roadside.is_empty or roadside.distance(position) > 5:
                audit.append(dict(source_wgs84=coord, id=props['tree_number'], reason='inside_mapped_road'))
                continue
            position = nearest_points(roadside, position)[0]
        if any(position.distance(Point(row['xy_m'])) < .7 for row in trees):
            continue
        correction = position.distance(original)
        if correction:
            audit.append(dict(source_wgs84=coord, id=props['tree_number'], reason='projected_to_nearby_roadside',
                              placed_xy_m=[position.x,position.y], correction_m=correction))
        diameter = positive_number(props.get('diameter_cm'), 18)
        radius = min(4.5, max(1.2, 1 + diameter * .065))
        trees.append(dict(id=f'TREE_OFFICIAL_{len(trees)+1:04d}', xy_m=[position.x,position.y],
                          latitude=lat+position.y/ky, longitude=lon+position.x/kx, height_m=min(12, 2.7 * radius),
                          crown_radius_m=radius, prototype=rng.randrange(4), yaw_rad=rng.uniform(0, math.tau),
                          placement='official tree adjusted to mapped roadside' if correction else 'official street tree coordinate',
                          source_tree_id=props['tree_number'], species=props['species'], correction_m=correction))
    return trees, audit


def lamp_objects(rows, road, verge, blocked, view):
    lamps, audit = [], []
    roadside = verge.buffer(-.18).intersection(view.buffer(-.1))
    for index, (point, props, coord) in enumerate(rows, 1):
        record = dict(id=f'LAMP_SURVEY_{index:04d}', source_id=props.get('id'),
                      source_xy_m=[point.x,point.y], source_wgs84=coord)
        if blocked.covers(point) or not view.buffer(-.1).covers(point):
            audit.append(dict(record, reason='building_water_or_crop_edge'))
            continue
        position = point
        if road.covers(point):
            if roadside.is_empty or roadside.distance(point) > 4:
                audit.append(dict(record, reason='inside_mapped_road', distance_to_roadside_m=roadside.distance(point) if not roadside.is_empty else None))
                continue
            position = nearest_points(roadside, point)[0]
        if any(position.distance(Point(lamp['xy_m'])) < .45 for lamp in lamps):
            audit.append(dict(record, reason='duplicate_position'))
            continue
        correction = position.distance(point)
        if correction:
            audit.append(dict(record, id=f'LAMP_SOURCE_{index:04d}', reason='projected_to_nearby_roadside',
                              placed_xy_m=[position.x,position.y], correction_m=correction))
        heading = compass_heading(position, nearest_points(road.boundary, position)[0]) if not road.is_empty else 0
        lamps.append(dict(record, xy_m=[position.x,position.y], arm_heading_rad=heading, correction_m=correction,
                          surface='SIDEWALK' if correction else 'DSM',
                          placement='MOIS point adjusted to mapped roadside' if correction else 'MOIS original coordinate'))
    return lamps, audit


def coordinate_streets(prepared, mapped_road, data, seed, offline, *, view_size=None):
    half = prepared['extent_m'] / 2
    view = box(-half, -half, half, half)
    layers = project_features(prepared, data)
    water, coast_source = coastal_water(layers['coastline'], view, prepared, offline)
    building = union_all([shape(row['footprint']) for row in prepared['buildings'] if not row.get('above_ground_model_excluded')])
    blocked = building.union(water)
    pavement = mapped_road.difference(water)
    surfaces = street_surfaces(pavement, blocked, view)
    road, sidewalk, road_audit = surfaces
    synthetic = dataset_streets(prepared, pavement, np.zeros((1,1), dtype=np.uint8), seed, surfaces=surfaces) or {}
    traffic = synthetic.get('traffic', dict(vehicles=[], signals=[], lamps=[]))
    rng = random.Random(seed)

    markings, confirmed_signals, crossing_centers, crossing_audit = crosswalk_objects(layers['crosswalk'],road,sidewalk.buffer(-.22),view)
    paint = union_all(markings)
    fallback_signals = [row for row in traffic['signals']
                        if all(Point(row['xy_m']).distance(center) >= 14 for center in crossing_centers)]
    for row in fallback_signals:
        row['placement'] = 'synthetic intersection geometry'
    placed_vehicle_signals, signal_audit = vehicle_signals(prepared, data['features'], road, blocked, view, fallback_signals)
    traffic['signals'] = confirmed_signals + placed_vehicle_signals
    trees, tree_audit = tree_objects(layers['street_tree'],road,sidewalk,building,water,view,prepared['origin_wgs84'],rng)
    lamps, review = lamp_objects(layers['streetlight'], road, sidewalk, blocked, view)
    if lamps:
        traffic['lamps'] = lamps
    for row in traffic['lamps']:
        row.setdefault('placement', 'synthetic roadside geometry')
    traffic['streetlight_review'] = review

    def footprint(row):
        return lengthwise_footprint(*row['xy_m'], row['heading_rad'], *row['dimensions_m'][:2])

    crossing_clearance = paint.buffer(.7)
    traffic['vehicles'] = [row for row in traffic['vehicles'] if footprint(row).disjoint(crossing_clearance)]
    trees_at = union_all([Point(row['xy_m']).buffer(1.5) for row in trees])
    parked, parking = plan_parking(prepared, data['features'], view, union_all([blocked, mapped_road, trees_at]), rng)
    traffic['vehicles'].extend(parked)
    traffic.update(crossings_clear=True, placement_source='Public coordinates where available; explicit geometric estimates')
    if not road.is_empty:
        focus = road.representative_point()
    else:
        focus = Point(0, 0)
    damage_half = half if view_size is None else view_size / 2
    safe_lookup = {key: [row for row in traffic[key] if max(map(abs,row['xy_m'])) <= damage_half-10]
                   for key in ('vehicles','signals','lamps')}
    terrain = prepared['background']['terrain']
    surfaces = list(synthetic.get('layers', []))
    additions = [('SIDEWALK', sidewalk), ('LANE_MARKING', paint),
                 ('AREA_COAST_WATER', water.difference(building).difference(road))]
    if not surfaces:
        additions.insert(0, ('ROAD', road))
    for name, geometry in additions:
        triangles = surface_triangles(geometry, terrain)
        if triangles:
            surfaces.append(dict(name=name, triangles=triangles, area_m2=geometry.area))
    available = {surface['name'] for surface in surfaces}
    for key in ('vehicles','signals','lamps'):
        traffic[key] = [row for row in traffic[key] if row['surface']=='DSM' or row['surface'] in available]
        ids = {row['id'] for row in traffic[key]}
        safe_lookup[key] = [row for row in safe_lookup[key] if row['id'] in ids]
    stats = dict(data['sources'], coastline_application=coast_source, crosswalk_markings=len(markings), crosswalk_alignment=crossing_audit,
                 confirmed_pedestrian_signals=len(confirmed_signals), **signal_audit,
                 surveyed_lamps=sum(row['correction_m']==0 for row in lamps), adjusted_lamps=sum(row['correction_m']>0 for row in lamps),
                 synthetic_lamps=sum(r['placement'].startswith('synthetic') for r in traffic['lamps']),
                 lamp_conflicts=sum(row['reason']!='projected_to_nearby_roadside' for row in review),
                 lamp_location_review=review, street_trees=len(trees), adjusted_trees=sum(row['correction_m']>0 for row in trees),
                 tree_location_review=tree_audit,
                 parking_points_used=len({pid for lot in parking['lots'] if lot['visible_vehicles'] for pid in lot['parking_ids']}),
                 parking_occupancy=parking)
    result = dict(source='User-provided NGII road boundaries, forest tree inventory, coastline and public point APIs',
                  aerial_ground=True, layers=surfaces, building_overlap_removed_m2=pavement.intersection(building).area,
                  camera_eye=[max(-half+.1,focus.x-4),max(-half+.1,focus.y-6)], camera_target=[focus.x,focus.y],
                  traffic=traffic, road_damage=choose_road_damage(safe_lookup,rng), official_sources=stats,
                  road_surface_source=road_audit, parking_occupancy=parking, vehicle_signal_placement=signal_audit)
    if trees:
        result['vegetation'] = dict(trees=trees, reference='Korea Forest Service street tree inventory')
    return result
