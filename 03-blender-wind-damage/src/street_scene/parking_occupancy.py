"""Place synthetic parked cars inside mapped outdoor parking boundaries."""

import math

from shapely import transform
from shapely.affinity import rotate
from shapely.geometry import Point, box, shape

from prepare_traffic import CAR_COLORS, CAR_SIZE, lengthwise_footprint
from runtime import projection


BAY_WIDTH_M = 2.60
BAY_DEPTH_M = 5.25
AISLE_WIDTH_M = 6.0


def parking_bays(outline, forbidden):
    rectangle = outline.minimum_rotated_rectangle
    if rectangle.geom_type != 'Polygon':
        return []
    corners = list(rectangle.exterior.coords)
    start, end = max(zip(corners, corners[1:]), key=lambda edge: math.dist(*edge))
    angle = math.atan2(end[1] - start[1], end[0] - start[0]) % math.pi
    safe = outline.buffer(-.30)
    if safe.is_empty:
        return []
    xmin, ymin, xmax, ymax = rotate(safe, -angle, origin=(0, 0), use_radians=True).bounds
    xmin, ymin, xmax, ymax = xmin + .02, ymin + .02, xmax - .02, ymax - .02
    heading = angle + math.pi / 2
    bays = []
    row_count = 1 + math.floor((ymax - ymin - BAY_DEPTH_M) / (BAY_DEPTH_M + AISLE_WIDTH_M))
    column_count = math.floor((xmax - xmin) / BAY_WIDTH_M)
    for row in range(row_count):
        y = ymin + BAY_DEPTH_M / 2 + row * (BAY_DEPTH_M + AISLE_WIDTH_M)
        for column in range(column_count):
            x = xmin + (column + .5) * BAY_WIDTH_M
            point = rotate(Point(x, y), angle, origin=(0, 0), use_radians=True)
            bay = lengthwise_footprint(point.x, point.y, heading, BAY_DEPTH_M, BAY_WIDTH_M)
            if safe.covers(bay) and not forbidden.intersects(bay):
                bays.append((point, heading + (math.pi if row % 2 else 0), bay))
    return bays


def plan_parking(prepared, features, view, forbidden, rng):
    project = projection(*prepared['origin_wgs84'])
    areas, points = [], []
    for feature in features:
        props = feature['properties']
        layer = props['layer']
        if layer == 'parking_area':
            areas.append((transform(shape(feature['geometry']), project, interleaved=False), props))
        elif layer == 'parking' and props.get('type_name') == '노외':
            points.append((transform(shape(feature['geometry']), project, interleaved=False), props))

    matched = set()
    used_bays, vehicles, audit = [], [], []
    forbidden = forbidden.buffer(.30)
    visible = view.buffer(-.5)
    for outline, area_props in areas:
        matches = [props for point, props in points if outline.covers(point)]
        matched.update(props['id'] for props in matches)
        try:
            reported = int(matches[0]['spaces']) if len(matches) == 1 else 0
        except (KeyError, TypeError, ValueError):
            reported = 0
        bays = [slot for slot in parking_bays(outline, forbidden)
                if all(slot[2].intersection(other).area < .01 for other in used_bays)]
        basis = 'api_spaces' if reported > 0 else 'simulated_bays'
        capacity = reported if reported > 0 else len(bays)
        target = (capacity + 1) // 2
        selected = rng.sample(bays, min(target, len(bays)))
        rendered = 0
        for point, heading, bay in selected:
            used_bays.append(bay)
            if not visible.covers(bay):
                continue
            kind = rng.choice(['sedan', 'suv'])
            vehicles.append(dict(id=f'PARKED_{len(vehicles)+1:03d}', kind=kind, color=rng.choice(CAR_COLORS),
                                 xy_m=[point.x, point.y], heading_rad=heading, dimensions_m=CAR_SIZE[kind],
                                 surface='DSM', placement='synthetic parking bay within official boundary'))
            rendered += 1
        audit.append(dict(archive=area_props.get('archive'), shape_record=area_props.get('record'),
                          parking_ids=[props['id'] for props in matches], capacity_basis=basis, capacity=capacity,
                          target=target, simulated_bays=len(bays), occupied=len(selected), visible_vehicles=rendered))

    unmatched = [dict(id=props['id'], name=props.get('name'), api_spaces=props.get('spaces'))
                 for _, props in points if props['id'] not in matched]
    return vehicles, dict(target_percent=50, lots=audit, points_without_matching_boundary=unmatched)
