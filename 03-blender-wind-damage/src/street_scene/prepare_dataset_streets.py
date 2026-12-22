"""Place synthetic traffic assets on mapped roads in an arbitrary dataset crop."""

import math
import random

import numpy as np
from shapely import box, contains_xy, distance, points, union_all
from shapely.geometry import Point, shape
from shapely.ops import nearest_points

from parking_occupancy import plan_parking
from prepare_streets import surface_triangles
from prepare_traffic import CAR_COLORS, CAR_SIZE, lengthwise_footprint
from signal_placement import vehicle_signals
from runtime import scale


STREET_SCHEMA = 'binary_street_damage_v1'


def water_area(labels, size):
    row, col = np.where(labels == 80)
    dx, dy = size / labels.shape[1], size / labels.shape[0]
    west, north = col * dx - size / 2, size / 2 - row * dy
    return union_all(box(west, north - dy, west + dx, north))


def compass_heading(origin, target):
    return math.atan2(target.y - origin.y, target.x - origin.x)


def choose_road_damage(traffic, rng):
    damage = []
    for role, assets, modes in (
        ('traffic_signal', traffic['signals'], ('bent_pole_and_dark_signal', 'drooping_signal_arm')),
        ('streetlight', traffic['lamps'], ('leaning_streetlight', 'fallen_streetlight')),
        ('vehicle', traffic['vehicles'], ('vehicle_rolled_onto_side', 'roof_dent_from_windborne_panel', 'shattered_rear_window')),
    ):
        if assets:
            row = rng.choice(assets)
            damage.append(dict(role=role, source_object=row['id'], appearance=rng.choice(modes),
                               arm_heading_rad=row.get('arm_heading_rad')))
    return damage


def street_surfaces(mapped_road, blocked, view):
    road = mapped_road.difference(blocked)
    sidewalk = road.buffer(2).difference(road.union(blocked)).intersection(view)
    audit = dict(source='road_boundary_only', official_carriageway_m2=0, official_sidewalk_m2=0,
                 mapped_boundary_unclassified_m2=round(mapped_road.area, 3))
    return road, sidewalk, audit


def roadside_trees(prepared, road, sidewalk, blocked, view, traffic, seed):
    rng = random.Random(f'{seed}:roadside-trees')
    clearance = union_all([Point(asset['xy_m']).buffer(2.5)
                           for assets in (traffic['vehicles'], traffic['signals'], traffic['lamps'])
                           for asset in assets])
    planting = (road.buffer(7).difference(union_all([
        road.union(sidewalk).buffer(1.5), blocked.buffer(2.8), clearance,
    ])).intersection(view.buffer(-4)))
    if planting.is_empty:
        return []

    limit = min(25, max(2, round((view.bounds[2] - view.bounds[0]) / 20)))
    lon, lat = prepared['origin_wgs84']
    kx, ky = scale(lat)
    west, south, east, north = planting.bounds
    x, y = np.meshgrid(np.arange(west + .5, east, 2), np.arange(south + .5, north, 2))
    inside = contains_xy(planting, x, y)
    positions = list(zip(x[inside], y[inside]))
    rng.shuffle(positions)
    trees = []
    for x, y in positions:
        if any(math.hypot(x - tx, y - ty) < 6 for tx, ty in (tree['xy_m'] for tree in trees)):
            continue
        trees.append(dict(id=f'TREE_{len(trees) + 1:03d}', xy_m=[x, y],
                          latitude=lat + y / ky, longitude=lon + x / kx,
                          height_m=rng.uniform(4, 7), crown_radius_m=rng.uniform(1.4, 2.4),
                          prototype=rng.randrange(4), yaw_rad=rng.uniform(0, math.tau),
                          placement='synthetic roadside planting'))
        if len(trees) == limit:
            break
    return trees


def dataset_streets(prepared, mapped_road, labels, seed, *, surfaces=None, parking_features=(),
                    signal_features=(), plant_trees=True, view_size=None, require_all_facilities=True):
    size = prepared['extent_m']
    scene_region = box(-size / 2, -size / 2, size / 2, size / 2)
    half = (size if view_size is None else view_size) / 2
    view = box(-half, -half, half, half)
    margin = view.buffer(-8)
    footprints = [shape(r['footprint']) for r in prepared['buildings'] if not r.get('above_ground_model_excluded')]
    buildings = union_all(footprints)
    batch_placement = surfaces is None
    blocked = buildings.union(water_area(labels, size))
    if batch_placement:
        surfaces = street_surfaces(mapped_road, blocked, scene_region)
    road, sidewalk, road_audit = surfaces
    if road.is_empty or margin.is_empty or sidewalk.is_empty:
        return None

    rng = random.Random(seed)
    curb = road.boundary
    lanes = road.buffer(-.35)
    pole_area = sidewalk.buffer(-.22).intersection(margin)
    ticks = np.arange(-half + 8, half - 7, 5)
    x, y = np.meshgrid(ticks, ticks)
    inside = contains_xy(lanes, x, y)
    locations = list(zip(x[inside], y[inside]))
    rng.shuffle(locations)
    vehicles, lamps, signals, occupied, poles = [], [], [], [], []
    limit = min(18, max(2, round((2 * half) / 28)))

    for x, y in locations:
        if len(vehicles) == limit:
            break
        position = Point(x, y)
        edge = nearest_points(position, curb)[1]
        heading = compass_heading(edge, position) + math.pi / 2
        if rng.randrange(2):
            heading += math.pi
        kind = rng.choice(list(CAR_SIZE))
        length, width, _ = CAR_SIZE[kind]
        footprint = lengthwise_footprint(x, y, heading, length, width)
        if not lanes.covers(footprint) or any(footprint.distance(other) < 3 for other in occupied):
            continue
        occupied.append(footprint)
        vehicles.append(dict(id=f'CAR_{len(vehicles)+1:02d}', kind=kind, color=rng.choice(CAR_COLORS),
                             xy_m=[x, y], heading_rad=heading, dimensions_m=CAR_SIZE[kind], surface='ROAD'))

    if not vehicles or pole_area.is_empty:
        return None

    def pole_near(center, reach, spacing):
        nearby = pole_area.intersection(center.buffer(reach))
        if nearby.is_empty:
            return None
        pole = nearest_points(center, nearby)[1]
        if any(pole.distance(other) < spacing for other in poles):
            return None
        return pole

    # An intersection requires at least three separate connected sectors on the road.
    xy = np.asarray(locations)
    wide = distance(points(xy), curb) >= 3
    centers = xy[wide]
    if len(centers):
        angle = np.arange(32) * math.tau / 32
        radii = np.maximum(12, distance(points(centers), curb) + 6)[:, None]
        dx, dy = radii * np.cos(angle), radii * np.sin(angle)
        x, y = np.split(centers, 2, axis=1)
        branches = contains_xy(road, x + dx, y + dy) & contains_xy(road, x + dx*.55, y + dy*.55)
        spoke_count = (branches & ~np.roll(branches, 1, axis=1)).sum(axis=1)
        for x, y in centers[spoke_count >= 3]:
            if len(signals) == 4:
                break
            center = Point(x, y)
            pole = pole_near(center, 14, 37)
            if pole is None:
                continue
            inward = compass_heading(pole, center)
            poles.append(pole)
            signals.append(dict(id=f'SIGNAL_{len(signals)+1:02d}', xy_m=[pole.x, pole.y],
                                arm_heading_rad=inward, face_heading_rad=inward + math.pi / 2,
                                arm_length_m=max(2.2, min(5.5, pole.distance(center)*.82)), aspect='red', surface='DSM'))

    boundaries = getattr(curb, 'geoms', [curb])
    roadside = [line.interpolate(offset) for line in boundaries for offset in range(5, int(line.length), 15)]
    rng.shuffle(roadside)
    for edge in roadside:
        if len(lamps) == limit:
            break
        pole = pole_near(edge, 2.3, 18)
        if pole is None:
            continue
        poles.append(pole)
        lamps.append(dict(id=f'LAMP_{len(lamps)+1:02d}', xy_m=[pole.x, pole.y],
                         arm_heading_rad=compass_heading(pole, edge), surface='DSM'))
    if not lamps:
        return None

    parking = None
    if parking_features:
        parked, parking = plan_parking(prepared, parking_features, view, blocked.union(mapped_road), rng)
        vehicles.extend(parked)
    signals, signal_audit = vehicle_signals(prepared, signal_features, road, blocked, view, signals)
    traffic = dict(vehicles=vehicles, signals=signals, lamps=lamps, crossings_clear=None,
                   placement_source='Synthetic positions constrained to mapped road and roadside geometry.')
    damage = choose_road_damage(traffic, rng)

    terrain = prepared['background']['terrain']
    triangles = surface_triangles(road, terrain)
    if not triangles:
        return None
    x, y = vehicles[0]['xy_m']
    result = dict(source='NGII continuous topographic road polygons; modelled roadside verge and synthetic traffic.',
                aerial_ground=True, road_damage=damage, layers=[dict(name='ROAD', triangles=triangles, area_m2=road.area)],
                road_surface_source=road_audit, vehicle_signal_placement=signal_audit,
                building_overlap_removed_m2=mapped_road.intersection(buildings).area,
                camera_eye=[x+4, y-5], camera_target=[x, y],
                traffic=traffic)
    if parking is not None:
        result['parking_occupancy'] = parking
    if batch_placement and plant_trees:
        if require_all_facilities and not signals:
            return None
        trees = roadside_trees(prepared, road, sidewalk, blocked, view, traffic, seed)
        if require_all_facilities and not trees:
            return None
        if trees:
            result['vegetation'] = dict(trees=trees, reference='Synthetic planting along mapped roads')
    return result
