"""Check official road polygons against building geometry before scene generation."""
from runtime import ROOT, projection, read_json

from shapely import transform, union_all
from shapely.geometry import LineString, box, shape
from shapely.ops import polygonize


ROAD_INTERIOR_MARGIN_M = 1.0
MIN_ROAD_OVERLAP_M2 = 15.0
MIN_ROAD_FRACTION = .70
MIN_INTERIOR_FRACTION = .50
NATIVE_CANDIDATE_MIN_IOU = .55  # Same acceptance floor as prepare_region.


def project_official_features(records, origin, layer):
    project = projection(*origin)
    return union_all([transform(shape(row['geometry']), project, interleaved=False)
                      for row in records if row['properties']['layer'] == layer])


def native_ground_section(record, road):
    meshes = record['native']['meshes']
    vertices = [point for mesh in meshes for point in mesh['vertices']]
    if not vertices:
        return 0., 0.
    xs, ys, zs = zip(*vertices)
    bottom, top = min(zs), max(zs)
    if bottom == top or not road.intersects(box(min(xs), min(ys), max(xs), max(ys))):
        return 0., 0.
    elevation = bottom + min(1., (top - bottom) / 4)
    segments = []
    for mesh in meshes:
        vertices = mesh['vertices']
        for face in mesh['faces']:
            corners = [vertices[index] for index in face]
            intersections = []
            for a, b in zip(corners, corners[1:] + corners[:1]):
                if (a[2] <= elevation < b[2]) or (b[2] <= elevation < a[2]):
                    t = (elevation - a[2]) / (b[2] - a[2])
                    intersections.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
            if len(intersections) == 2 and intersections[0] != intersections[1]:
                segments.append(LineString(intersections))
    walls = union_all(segments, grid_size=.005)
    if walls.is_empty:
        return 0., 0.
    ground = union_all(list(polygonize(walls)))
    return walls.intersection(road).length, ground.intersection(road).area


def apply_road_building_check(prepared, street_config):
    road_file = (street_config or {}).get('official_layers')
    if road_file is None:
        return prepared
    records = read_json(ROOT / road_file)['features']
    road = project_official_features(records, prepared['origin_wgs84'], 'road')
    if road.is_empty:
        raise ValueError('Missing official road polygons for the building overlap check')
    return apply_mapped_road_building_check(prepared, road, road_file)


def apply_mapped_road_building_check(prepared, road, source):
    interior = road.buffer(-ROAD_INTERIOR_MARGIN_M)
    native_review_road = road.buffer(-.15)
    buildings, excluded, review = [], [], []
    for record in prepared['buildings']:
        if record.get('above_ground_model_excluded'):
            buildings.append(record)
            continue
        footprint = shape(record['footprint'])
        if footprint.area <= 0:
            buildings.append(record)
            continue
        overlap = footprint.intersection(road).area
        fraction = overlap / footprint.area
        interior_fraction = footprint.intersection(interior).area / footprint.area
        best_iou = max((row['iou'] for row in record.get('source_candidates', [])), default=None)
        row = dict(building_id=record['building_id'], geometry_kind=record['geometry_kind'],
                   road_overlap_m2=round(overlap, 3), road_fraction=round(fraction, 4),
                   road_interior_fraction=round(interior_fraction, 4), best_vworld_candidate_iou=best_iou)
        if (record['geometry_kind'] == 'footprint_extrusion'
                and overlap >= MIN_ROAD_OVERLAP_M2 and fraction >= MIN_ROAD_FRACTION
                and interior_fraction >= MIN_INTERIOR_FRACTION
                and (best_iou is None or best_iou < NATIVE_CANDIDATE_MIN_IOU)):
            excluded.append(dict(row, reason='generated_footprint_with_major_road_conflict'))
            continue
        if record['geometry_kind'] == 'vworld_original':
            wall_length, ground_area = native_ground_section(record, native_review_road)
            if wall_length >= 1 or ground_area >= 1 or overlap >= MIN_ROAD_OVERLAP_M2:
                review.append(dict(row, near_ground_wall_on_road_m=round(wall_length, 2),
                                   near_ground_section_on_road_m2=round(ground_area, 2),
                                   reason='original_mesh_or_reference_footprint_conflict'))
        elif overlap >= MIN_ROAD_OVERLAP_M2:
            review.append(dict(row, reason='generated_footprint_below_exclusion_criteria'))
        buildings.append(record)
    audit = dict(official_layers=str(source), inspected_buildings=len(prepared['buildings']),
                 thresholds=dict(road_overlap_m2=MIN_ROAD_OVERLAP_M2, road_fraction=MIN_ROAD_FRACTION,
                                 road_interior_fraction=MIN_INTERIOR_FRACTION, road_margin_m=ROAD_INTERIOR_MARGIN_M,
                                 matching_iou_floor=NATIVE_CANDIDATE_MIN_IOU),
                 excluded=excluded, review=review)
    return dict(prepared, buildings=buildings, road_building_conflicts=audit)
