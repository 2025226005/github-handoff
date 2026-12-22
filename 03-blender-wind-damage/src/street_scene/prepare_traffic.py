"""Reproducible traffic and street fixture placement on the prepared road plan."""
import math
import random

from shapely.affinity import rotate, translate
from shapely.geometry import Point, box
from shapely.ops import nearest_points, unary_union


CAR_SIZE = {
    'sedan': (4.55, 1.82, 1.46),
    'suv': (4.63, 1.91, 1.74),
    'van': (4.83, 1.99, 1.94),
}
CAR_COLORS = ['silver', 'navy', 'white', 'maroon', 'graphite', 'bronze']


def axis_at(line, distance):
    a = line.interpolate(max(0, distance - 1))
    b = line.interpolate(min(line.length, distance + 1))
    return math.atan2(b.y - a.y, b.x - a.x)


def lengthwise_footprint(x, y, heading, length, width):
    outline = box(-length / 2, -width / 2, length / 2, width / 2)
    return translate(rotate(outline, heading, use_radians=True, origin=(0, 0)), x, y)


def prepare_traffic(config, road, sidewalk, centerlines, crossings, trees):
    rng = random.Random(config['seed'])
    crosswalk_clear = unary_union([line.buffer(3) for line in crossings])
    vehicle_area = road.buffer(-.42).difference(crosswalk_clear)
    types = list(CAR_SIZE)
    vehicles, occupied = [], []
    pockets = [(i, direction) for i in range(len(centerlines)) for direction in (1, -1)]
    for attempt in range(3):
        for approach, direction in pockets:
            if len(vehicles) == config['vehicle_count']:
                break
            line = centerlines[approach]
            # The annotated approach runs from the outer edge toward the intersection.
            candidates = list(range(7, int(line.length) - 6, 2))
            rng.shuffle(candidates)
            kind = types[len(vehicles) % len(types)]
            length, width, height = CAR_SIZE[kind]
            for distance in candidates:
                center = line.interpolate(distance)
                heading = axis_at(line, distance)
                if direction < 0:
                    heading += math.pi
                offset = config['lane_offset_m']
                x = center.x + math.sin(heading) * offset
                y = center.y - math.cos(heading) * offset
                outline = lengthwise_footprint(x, y, heading, length, width)
                if not vehicle_area.covers(outline) or any(outline.distance(item) < 1.7 for item in occupied):
                    continue
                occupied.append(outline)
                vehicles.append(dict(id=f'CAR_{len(vehicles)+1:02d}', kind=kind, color=rng.choice(CAR_COLORS),
                                     xy_m=[x, y], heading_rad=heading, dimensions_m=[length, width, height],
                                     approach=approach, inbound=direction > 0))
                break
    if len(vehicles) != config['vehicle_count']:
        raise RuntimeError(f'Only {len(vehicles)} vehicles fit safely out of {config["vehicle_count"]}')

    placeable = sidewalk.buffer(-.28)
    if placeable.is_empty:
        raise RuntimeError('No usable sidewalk area for poles')
    tree_clearance = unary_union([Point(tree['xy_m']).buffer(1.15) for tree in trees])
    signals, lamps = [], []
    pole_centers = []

    def pole_near(target, search_m):
        available = placeable.intersection(target.buffer(search_m)).difference(tree_clearance)
        if pole_centers:
            available = available.difference(unary_union([p.buffer(2.4) for p in pole_centers]))
        if available.is_empty:
            return None
        return nearest_points(target, available)[1]

    assigned = set()
    for cross in crossings:
        index = min(range(len(centerlines)), key=lambda i: centerlines[i].distance(cross.centroid))
        if index in assigned:
            raise RuntimeError('Multiple signal crossings matched the same approach')
        assigned.add(index)
        line = centerlines[index]
        along = line.project(cross.centroid)
        heading = axis_at(line, along)
        # Right curb on each approach, beside its crosswalk; head faces incoming traffic.
        center = line.interpolate(along)
        candidates = sorted((Point(p) for p in cross.coords),
                            key=lambda p: (p.x-center.x)*math.sin(heading)-(p.y-center.y)*math.cos(heading),
                            reverse=True)
        pole = next((p for end in candidates if (p := pole_near(end, 7)) is not None), None)
        if pole is None:
            raise RuntimeError(f'No clear sidewalk for signal at crossing {index+1}')
        pole_centers.append(pole)
        inward = math.atan2(center.y-pole.y, center.x-pole.x)
        arm_m = max(2.2, min(5.5, pole.distance(center) * .82))
        signals.append(dict(id=f'SIGNAL_{len(signals)+1:02d}', xy_m=[pole.x, pole.y], arm_heading_rad=inward,
                            face_heading_rad=heading + math.pi, arm_length_m=arm_m, aspect='red',
                            approach=index))

    for index, line in enumerate(centerlines):
        start = rng.uniform(9, 16)
        spacing = config['lamp_spacing_m']
        for step in range(0, max(0, int(line.length - start - 6)), spacing):
            position = start + step
            center = line.interpolate(position)
            heading = axis_at(line, position)
            # Offset toward the verge, alternating sides on longer approaches.
            side = 1 if (index + step // spacing) % 2 else -1
            target = Point(center.x + side * math.sin(heading)*8, center.y - side*math.cos(heading)*8)
            pole = pole_near(target, 8)
            if pole is None or crosswalk_clear.distance(pole) < 1.2:
                continue
            if any(pole.distance(Point(lamp['xy_m'])) < 13 for lamp in lamps):
                continue
            pole_centers.append(pole)
            lamps.append(dict(id=f'LAMP_{len(lamps)+1:02d}', xy_m=[pole.x, pole.y],
                              arm_heading_rad=math.atan2(center.y-pole.y, center.x-pole.x)))
    if not lamps:
        raise RuntimeError('No usable locations for streetlights')

    return dict(
        seed=config['seed'], vehicles=vehicles, signals=signals, lamps=lamps,
        placement_source='Synthetic static placements using annotated road, sidewalk and crossing geometry.',
        vehicles_inside_road_with_clearance=True, crossings_clear=True,
    )
