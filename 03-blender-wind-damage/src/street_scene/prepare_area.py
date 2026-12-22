"""Build the wider streets, shores and planting outlines from aerial annotations."""
from math import atan2
from collections import Counter

from shapely import union_all
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import nearest_points, polygonize, unary_union


def prepare_area(config, footprints, junction_surfaces, official_road=None, official_coast=None):
    # The input crop has the same origin and 1 km extent as the orthophoto.
    boundary = box(-500, -500, 500, 500)

    def local(point):
        x, y = point
        return (x - 500, 500 - y)

    def polygon(points):
        result = Polygon([local(p) for p in points])
        if not result.is_valid:
            raise ValueError('Invalid aerial polygon in the 1 km street plan')
        return result

    occupied = unary_union([geometry for _, geometry in junction_surfaces] + footprints)
    sea = polygon(config['water']).intersection(boundary)
    if official_coast is not None:
        terrain_faces = polygonize(union_all([boundary.boundary, official_coast], grid_size=.001))
        offshore = Point(0, -480)
        sea = next((face for face in terrain_faces if face.covers(offshore)), None)
        if sea is None or not (0 < sea.area < boundary.area / 2):
            raise ValueError('The surveyed coastline does not separate the pilot land and sea')
    sea = sea.difference(occupied)
    blocked = occupied.union(sea)
    centerlines = [(LineString([local(p) for p in points]), width) for width, points in config['roads']]
    road_outline = unary_union([line.buffer(width / 2, cap_style='flat', join_style='round')
                                for line, width in centerlines]).intersection(boundary)
    if official_road is not None:
        road_outline = official_road.intersection(boundary)
    road = road_outline.difference(blocked)
    promenade = polygon(config['promenade']).intersection(boundary).difference(blocked.union(road))
    beach = polygon(config['beach']).intersection(boundary).difference(blocked.union(road).union(promenade))
    # A simple sidewalk follows the wider roads. Alley widths are traced curb to curb.
    side_outline = unary_union([line.buffer(width / 2 + 1.7, cap_style='flat')
                                for line, width in centerlines if width >= 10]).intersection(boundary)
    if official_road is not None:
        side_outline = road_outline.buffer(1.7).intersection(side_outline)
    sidewalk = side_outline.difference(road_outline.union(blocked).union(promenade).union(beach))
    surfaces = [('AREA_ROAD', road), ('AREA_SIDEWALK', sidewalk), ('AREA_PROMENADE', promenade),
                ('AREA_BEACH', beach), ('AREA_COAST_WATER', sea)]
    if any(surface.is_empty for _, surface in surfaces):
        raise RuntimeError('An outlined road, promenade, beach, or sea layer is empty')
    green = [(name, spacing, polygon(points)) for name, spacing, points in config['green']]
    return surfaces, green


def prepare_surveyed_lamps(points, project, footprints, surfaces, reviewed_roadside):
    paved = dict(surfaces)
    road = unary_union([paved[name] for name in ('ROAD', 'AREA_ROAD') if name in paved])
    road = road.difference(paved.get('TRAFFIC_ISLAND', Polygon()))
    edge = road.boundary
    buildings = unary_union(footprints)
    water = paved['AREA_COAST_WATER']
    supports = ('TRAFFIC_ISLAND', 'SIDEWALK', 'AREA_SIDEWALK', 'AREA_PROMENADE',
                'PARKING_PAVEMENT', 'PARKING_ACCESS', 'LINK_PAVEMENT', 'AREA_BEACH')
    lamps = []
    review = []
    for index, entry in enumerate(points, 1):
        lon, lat = entry['geometry']['coordinates']
        source = Point(project(lon, lat))
        xy = [source.x, source.y]
        record = dict(id=f'LAMP_SURVEY_{index:03d}', source_xy_m=xy, source_wgs84=[lon, lat],
                      source_id=entry['properties']['id'])
        conflicts = [name for name, geometry in [('modeled_building', buildings), ('modeled_water', water),
                                                ('modeled_carriageway', road)] if geometry.covers(source)]
        if conflicts:
            review.append(dict(record, reason=conflicts[0], conflicts=conflicts,
                               road_edge_distance_m=round(source.distance(edge), 3)))
            continue
        surface = next((name for name in supports if name in paved and paved[name].covers(source)), 'DSM')
        target = nearest_points(source, road)[1]
        lamps.append(dict(record, xy_m=xy, surface=surface, correction_m=0,
                          on_aerial_reviewed_roadside=reviewed_roadside.covers(source),
                          arm_heading_rad=atan2(target.y - source.y, target.x - source.x),
                          placement='MOIS original coordinate'))
    summary = dict(source_points=len(points), placed=len(lamps), moved=0, max_correction_m=0,
                   on_aerial_reviewed_roadside=sum(row['on_aerial_reviewed_roadside'] for row in lamps),
                   review_points=len(review), review_by_reason=dict(Counter(row['reason'] for row in review)))
    return lamps, summary, review
