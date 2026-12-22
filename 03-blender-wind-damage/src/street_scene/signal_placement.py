"""Build vehicle signals at their published installation coordinates."""

import math

from shapely.geometry import Point
from shapely.ops import nearest_points

from runtime import projection


def vehicle_signals(prepared, features, road, blocked, view, fallback):
    project = projection(*prepared['origin_wgs84'])
    signals, withheld = [], []
    anchors = set()
    for feature in features:
        props = feature['properties']
        if props['layer'] != 'traffic_signal':
            continue
        coordinates = feature['geometry']['coordinates']
        xy = project(*coordinates)
        point = Point(xy)
        key = tuple(coordinates)
        record = dict(source_id=props['id'], source_wgs84=coordinates,
                      source_installation=props.get('installation'), source_type=props.get('type_name'))
        if not view.covers(point) or blocked.covers(point):
            withheld.append(dict(record, reason='outside_crop_or_building_water_conflict'))
            continue
        if key in anchors:
            withheld.append(dict(record, reason='shared_pole_coordinate'))
            continue
        anchors.add(key)
        heading = 0.0
        if not road.is_empty:
            edge = nearest_points(road.boundary, point)[0]
            start, end = (edge, point) if road.contains(point) else (point, edge)
            heading = math.atan2(end.y - start.y, end.x - start.x)
        installation = str(props.get('installation') or '').strip().replace(' ', '')
        short_arm = installation in {'2', '02', '측주식종형'}
        signals.append(dict(record, id=f'SIGNAL_SURVEY_{len(signals)+1:04d}', xy_m=list(xy),
                            arm_heading_rad=heading, face_heading_rad=heading + math.pi / 2,
                            arm_length_m=.35 if short_arm else 5.5, aspect='red', surface='DSM',
                            placement='National traffic signal API coordinate', orientation_source='estimated from road geometry'))
    return signals or fallback, dict(official_vehicle_signals=len(signals),
                                     synthetic_vehicle_signals=0 if signals else len(fallback),
                                     withheld=withheld)
