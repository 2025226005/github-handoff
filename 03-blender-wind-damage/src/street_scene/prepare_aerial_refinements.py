"""Model the missing surfaces traced in the aligned aerial comparison."""
import math
import random

from shapely.geometry import LineString, Polygon
from shapely.ops import substring, unary_union

from prepare_traffic import CAR_COLORS, CAR_SIZE, axis_at, lengthwise_footprint


def audit_coordinate(frame, pixel):
    cx, cy = frame['center_xy_m']
    width, height = frame['size_px']
    spacing = frame['width_m'] / width
    x, y = pixel
    return cx + (x - width / 2) * spacing, cy - (y - height / 2) * spacing


def crossing_paint(line, paved, setback=.6, stripe_depth=1.45):
    shapes = []
    inner = line.intersection(paved.buffer(-setback))
    for segment in getattr(inner, 'geoms', [inner]):
        if segment.geom_type != 'LineString':
            continue
        for start in range(0, int(segment.length * 10) - 4, 10):
            shapes.append(substring(segment, start / 10, start / 10 + .48).buffer(stripe_depth, cap_style='flat'))
    return unary_union(shapes).intersection(paved.buffer(-.15))


def prepare_aerial_refinements(config, road_outline, footprints, seed):
    def point(pixel):
        return audit_coordinate(config['frame'], pixel)

    def polygon(pixels):
        geometry = Polygon([point(item) for item in pixels])
        if not geometry.is_valid:
            raise ValueError('Invalid aerial refinement outline')
        return geometry

    link_outline = polygon(config['link_polygon_px'])
    access_outline = polygon(config['parking_access_px'])
    crossing = LineString([point(p) for p in config['link_crossing_px']])
    lots = [(row, polygon(row['polygon_px'])) for row in config['parking']]
    footprint_bounds = unary_union([road_outline, link_outline, access_outline, *(lot for _, lot in lots)]).envelope
    buildings = unary_union([p for p in footprints if p.intersects(footprint_bounds)])
    driveable = road_outline.difference(buildings)
    link = link_outline.difference(road_outline.union(buildings))
    access = access_outline.difference(road_outline.union(link).union(buildings))
    crossing_marks = crossing_paint(crossing, link)
    islands = unary_union([polygon(item) for item in config['islands_px']]).intersection(driveable.buffer(-.45))
    if link.is_empty or crossing_marks.is_empty or islands.is_empty:
        raise RuntimeError('Expected a connection, crossing, and traffic island')

    no_paint = islands.buffer(.5)
    geometry_for_guides = driveable.buffer(-.25).difference(no_paint)
    lines = []
    for pixels in config['guides_px']:
        line = LineString([point(p) for p in pixels])
        for start in range(0, int(line.length), 5):
            lines.append(substring(line, start, min(line.length, start + 2.25)).buffer(.085, cap_style='flat'))
    for pixels in config['stop_bars_px']:
        lines.append(LineString([point(p) for p in pixels]).buffer(.15, cap_style='flat'))
    guides = unary_union(lines).intersection(geometry_for_guides)

    rng = random.Random(seed)
    pavement, stripes, parked, parking_records = [], [], [], []
    for config_lot, outline in lots:
        lot = outline.difference(driveable.union(link).union(access).union(buildings))
        safe = lot.buffer(-.4)
        bays = []
        for row in config_lot['rows_px']:
            line = LineString([point(p) for p in row['line']])
            side = row['side']
            tangent = axis_at(line, line.length / 2)
            heading = tangent + side * math.pi / 2
            for step in range(1, int(line.length / 2.6)):
                mouth = line.interpolate(step * 2.6)
                x = mouth.x + math.cos(heading) * 2.65
                y = mouth.y + math.sin(heading) * 2.65
                bay = lengthwise_footprint(x, y, heading, 5.25, 2.52)
                if not safe.covers(bay) or any(bay.intersection(other[3]).area > .05 for other in bays):
                    continue
                bays.append((x, y, heading, bay))
                front = math.cos(heading), math.sin(heading)
                left = -front[1], front[0]
                for sign in (-1, 1):
                    a = (x + sign * left[0] * 1.28 - front[0] * 2.6,
                         y + sign * left[1] * 1.28 - front[1] * 2.6)
                    b = (a[0] + front[0] * 5.2, a[1] + front[1] * 5.2)
                    stripes.append(LineString([a, b]).buffer(.065, cap_style='flat'))
        occupied = (len(bays) + 1) // 2
        pavement.append(lot)
        parking_records.append(dict(name=config_lot['name'], bays=len(bays), parked=occupied))
        for x, y, heading, _ in rng.sample(bays, occupied):
            kind = rng.choice(['sedan', 'suv'])
            parked.append(dict(id=f'PARKED_{len(parked)+1:02d}', kind=kind, color=rng.choice(CAR_COLORS),
                               xy_m=[x, y], heading_rad=heading, dimensions_m=list(CAR_SIZE[kind]),
                               surface='PARKING_PAVEMENT', placement='synthetic_marked_bay'))
    parking = unary_union(pavement)
    return dict(link=link, crossing_marks=crossing_marks, islands=islands, guides=guides,
                parking=parking, access=access, bays=unary_union(stripes).intersection(parking),
                parked=parked, lots=parking_records)
