"""Turn hand-marked aerial crowns and green outlines into repeatable plant placements."""
import math
import random

from shapely.geometry import Point, Polygon, mapping
from shapely.ops import unary_union


def prepare_vegetation(config, local, roads, sidewalk, footprints, boundary, lon, lat, kx, ky):
    rng = random.Random(config['seed'])
    patches = []
    trees = []
    observed_skipped = []
    marked = [Polygon([local(p) for p in item['polygon_px']]) for item in config['patches']]
    for area in marked:
        if not area.is_valid:
            raise ValueError('Invalid vegetation patch outline')
    selected_bounds = unary_union(marked + [Point(local(p[:2])) for p in config['trees_px']]).envelope.buffer(10)
    buildings = unary_union([p for p in footprints if p.intersects(selected_bounds)])
    hardscape = roads.union(sidewalk)
    prohibited = hardscape.buffer(.4).union(buildings.buffer(1.0))

    def add_tree(point, radius, provenance, patch=None):
        spacing = max(2.3, radius * 1.25)
        if (not boundary.contains(point) or prohibited.covers(point) or
                any(point.distance(Point(t['xy_m'])) < spacing for t in trees)):
            return False
        clearance = point.distance(buildings) if not buildings.is_empty else 99
        radius = min(radius, max(1.1, clearance - .35))
        x, y = point.x, point.y
        trees.append(dict(id=f'TREE_{len(trees) + 1:03d}', xy_m=[x, y],
                          latitude=lat + y / ky, longitude=lon + x / kx,
                          height_m=round(max(3.4, min(11, radius * rng.uniform(2.45, 3.15))), 2),
                          crown_radius_m=round(radius, 2), prototype=rng.randrange(4),
                          yaw_rad=round(rng.uniform(0, math.tau), 5),
                          placement=provenance, patch=patch))
        return True

    for x, y, crown_radius_px in config['trees_px']:
        point = Point(local((x, y)))
        px_per_meter = 1 / abs(local((x + 1, y))[0] - point.x)
        if not add_tree(point, crown_radius_px / px_per_meter, 'crown_marked_on_aerial'):
            observed_skipped.append([x, y])

    for item, area in zip(config['patches'], marked):
        available = area.intersection(boundary).difference(hardscape.union(buildings))
        if available.area < 1:
            continue
        name = item['name']
        patches.append(dict(name=name, area_m2=round(available.area, 3), geometry=mapping(available)))
        candidate_area = available.buffer(-1)
        if candidate_area.is_empty:
            continue
        spacing = float(item['tree_spacing_m'])
        count = max(1, round(candidate_area.area / spacing ** 2))
        minx, miny, maxx, maxy = candidate_area.bounds
        placed = 0
        for _ in range(count * 55):
            point = Point(rng.uniform(minx, maxx), rng.uniform(miny, maxy))
            if not candidate_area.contains(point):
                continue
            if any(point.distance(Point(t['xy_m'])) < spacing * .78 for t in trees):
                continue
            if add_tree(point, rng.uniform(1.7, 3.15), 'synthesized_within_mapped_green_patch', name):
                placed += 1
            if placed == count:
                break

    if not trees or not patches:
        raise RuntimeError('The reference produced no usable vegetation.')
    if any(prohibited.covers(Point(t['xy_m'])) for t in trees):
        raise RuntimeError('Vegetation intersects hardscape or a building.')
    return dict(reference=config['reference'], seed=config['seed'], trees=trees, patches=patches,
                rejected_crown_markers_px=observed_skipped,
                note='Species, individual heights, and tree positions within continuous patches are estimates.')
