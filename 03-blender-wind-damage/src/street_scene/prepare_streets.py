"""Prepare a separate road layer for an existing region, in the same local CRS."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'region_scene'))
from runtime import ROOT, projection, read_json, scale, write_json
from shapely import constrained_delaunay_triangles
from shapely.geometry import LineString, Point, Polygon, box, shape, mapping
from shapely.ops import nearest_points, substring, unary_union
from shapely.prepared import prep
from prepare_vegetation import prepare_vegetation
from prepare_traffic import prepare_traffic
from prepare_aerial_refinements import audit_coordinate, crossing_paint, prepare_aerial_refinements
from prepare_area import prepare_area, prepare_surveyed_lamps
from road_building_conflicts import apply_road_building_check, project_official_features


def polygon_parts(geometry):
    if geometry.geom_type == 'Polygon':
        if not geometry.is_empty:
            yield geometry
    elif hasattr(geometry, 'geoms'):
        for item in geometry.geoms:
            yield from polygon_parts(item)


def surface_triangles(geometry, terrain):
    if geometry.is_empty:
        return []
    triangles = []
    x0, y0, x1, y1 = geometry.bounds
    coverage = prep(geometry)
    for face in terrain['faces']:
        corners = [terrain['vertices'][i][:2] for i in face]
        xs, ys = zip(*corners)
        if max(xs) <= x0 or min(xs) >= x1 or max(ys) <= y0 or min(ys) >= y1:
            continue
        if not coverage.intersects(Polygon(corners)):
            continue
        # Quarterly triangles stay on one terrain plane for either quad diagonal.
        center = (sum(xs) / 4, sum(ys) / 4)
        for a, b in zip(corners, corners[1:] + corners[:1]):
            intersection = geometry.intersection(Polygon([a, b, center]))
            for part in polygon_parts(intersection):
                for triangle in constrained_delaunay_triangles(part).geoms:
                    if triangle.area > 1e-7:
                        vertices = list(triangle.exterior.coords)[:3]
                        if not triangle.exterior.is_ccw:
                            vertices.reverse()
                        triangles.append(vertices)
    return triangles


def boundary_segments(geometry):
    pieces = getattr(geometry, 'geoms', [geometry])
    segments = []
    for line in pieces:
        if line.geom_type not in {'LineString', 'LinearRing'} or line.length < .08:
            continue
        for start, end in zip(line.coords, list(line.coords)[1:]):
            if start != end:
                segments.append([start, end])
    return segments


def prepare(config_file, destination):
    config = read_json(config_file)
    region = ROOT / config['region']
    source = read_json(region / 'scene_plan.json')['prepared']
    source = apply_road_building_check(source, config)
    prepared = prepare_layers(config, source)
    prepared['base_blend'] = str(region / 'model.blend')
    if 'road_building_conflicts' in source:
        audit = source['road_building_conflicts']
        prepared['excluded_building_ids'] = [row['building_id'] for row in audit['excluded']]
        write_json(destination.parent / 'road_building_conflicts.json', audit)
    write_json(destination, prepared)
    return prepared


def prepare_layers(config, source):
    lon, lat = source['origin_wgs84']
    if 'origin_wgs84' in config and [lon, lat] != config['origin_wgs84']:
        raise ValueError('거리 지도 설정의 중심 좌표와 입력 좌표가 다릅니다.')
    if source['extent_m'] < config.get('minimum_size_m', 0):
        raise ValueError(f'거리 요소 전체를 담으려면 범위가 {config["minimum_size_m"]}m 이상이어야 합니다.')
    kx, ky = scale(lat)
    grid = config['image_grid']
    ox, oy = grid['crop_origin_px']
    cx, cy = grid['full_image_center_px']
    ppm = grid['pixels_per_meter']

    def local(point):
        x, y = point
        return ox + x / ppm - cx, cy - oy - y / ppm

    def grid_pixel(point):
        x, y = point
        return [(x + cx - ox) * ppm, (cy - oy - y) * ppm]

    raw_road = Polygon([local(p) for p in config['road_polygon']])
    if not raw_road.is_valid:
        raise ValueError('Road outline is self-intersecting.')
    annotation = config.get('aerial_refinements', {})
    continuations = annotation.get('road_continuations_px', [])
    surface_detail_enabled = bool(continuations) and annotation.get('surface_detail_enabled', False)
    if continuations:
        extensions = [Polygon([audit_coordinate(annotation['frame'], p) for p in pixels]) for pixels in continuations]
        if any(not area.is_valid or area.intersection(raw_road).area < 1 for area in extensions):
            raise ValueError('A drawn road continuation does not connect to the road')
        raw_road = unary_union([raw_road, *extensions])
    official_road = official_coast = None
    reviewed_roadside = Polygon()
    if 'official_layers' in config:
        records = read_json(ROOT / config['official_layers'])['features']
        official_road = project_official_features(records, (lon, lat), 'road')
        official_coast = project_official_features(records, (lon, lat), 'coastline')
        if official_road.is_empty or official_coast.is_empty:
            raise ValueError('Missing official road or coastline data for this region')
        road_review = config.get('reviewed_road_surface')
        if road_review is not None:
            outlines = [Polygon([audit_coordinate(road_review['frame'], p) for p in pixels])
                        for pixels in road_review['non_carriageway_px']]
            if any(not outline.is_valid for outline in outlines):
                raise ValueError('Invalid reviewed roadside outline')
            reviewed_roadside = official_road.intersection(unary_union(outlines))
            official_road = official_road.difference(reviewed_roadside)
        raw_road = official_road.intersection(raw_road.buffer(12))
    footprint_shapes = [shape(b['footprint']) for b in source['buildings'] if not b.get('above_ground_model_excluded')]
    outer = raw_road.buffer(config['sidewalk_width_m'], join_style='mitre')
    buildings = unary_union([p for p in footprint_shapes if p.intersects(outer)])
    road = raw_road.difference(buildings)
    sidewalk = outer.difference((raw_road if official_road is None else official_road).union(buildings))
    reviewed_roadside = reviewed_roadside.difference(unary_union(footprint_shapes))
    sidewalk = sidewalk.union(reviewed_roadside)
    refinements = None
    if 'aerial_refinements' in config:
        refinements = prepare_aerial_refinements(config['aerial_refinements'], raw_road, footprint_shapes,
                                                config['traffic']['seed'])
        sidewalk = sidewalk.difference(unary_union([refinements['link'], refinements['parking'], refinements['access']]))
    outlines = []
    for part in polygon_parts(road):
        outlines.append([[lat + y / ky, lon + x / kx] for x, y in part.exterior.coords])

    markings = []
    centerlines = [LineString([local(p) for p in points]) for points in config['marking_segments']]
    crossings = [LineString([local(p) for p in points]) for points in config['crossing_segments']]
    for line in centerlines:
        for start in range(0, int(line.length), 7):
            dash = substring(line, start, min(start + 3.2, line.length))
            markings.append(dash.buffer(.115, cap_style='flat'))
    for line in crossings:
        markings.append(crossing_paint(line, road, setback=.65, stripe_depth=1.6))
    paint = unary_union(markings).intersection(road.buffer(-.25))
    surfaces = [('ROAD', road), ('SIDEWALK', sidewalk), ('LANE_MARKING', paint)]
    if refinements is not None:
        # Replace junction markings over the raised island, and keep the side link
        # separate until its vehicle access can be confirmed in a street-level source.
        surfaces[2] = ('LANE_MARKING', paint.difference(refinements['islands'].buffer(.35)).union(refinements['guides']))
        surfaces.extend([
            ('LINK_PAVEMENT', refinements['link']), ('LINK_CROSSING', refinements['crossing_marks']),
            ('TRAFFIC_ISLAND', refinements['islands']), ('PARKING_PAVEMENT', refinements['parking']),
            ('PARKING_ACCESS', refinements['access']), ('PARKING_BAYS', refinements['bays']),
        ])
        if surface_detail_enabled:
            frame = annotation['frame']
            painted_surface = unary_union([
                Polygon([audit_coordinate(frame, p) for p in pixels]) for pixels in annotation['painted_surface_px']
            ]).intersection(road.buffer(-.2))
            yellow = unary_union([
                LineString([audit_coordinate(frame, p) for p in pixels]).buffer(.115, cap_style='flat')
                for pixels in annotation['center_yellow_px']
            ]).intersection(road.buffer(-.35).difference(refinements['islands'].buffer(.55)))
            surfaces[2] = ('LANE_MARKING', surfaces[2][1].difference(yellow.buffer(.14)))
            surfaces.extend([('COLORED_PAVEMENT', painted_surface), ('CENTER_YELLOW', yellow)])
    area_config = read_json(HERE / config['area_file']) if 'area_file' in config else None
    area_surfaces = []
    if area_config is not None:
        area_surfaces, area_green = prepare_area(area_config, footprint_shapes, surfaces, official_road, official_coast)
        surfaces.extend(area_surfaces)
    prepared = dict(
        region_origin_wgs84=[lon, lat],
        source=config['source'],
        layers=[dict(name=name, triangles=surface_triangles(geometry, source['background']['terrain']), area_m2=geometry.area)
                for name, geometry in surfaces],
        road_local=mapping(road), sidewalk_local=mapping(sidewalk), road_outlines_wgs84=outlines,
        camera_eye=local(config['camera_eye']), camera_target=local(config['camera_target']),
        raw_road_area_m2=raw_road.area, building_overlap_removed_m2=raw_road.intersection(buildings).area,
    )
    if 'ground_color' in config:
        prepared['ground_color'] = config['ground_color']
    if config.get('aerial_ground'):
        prepared['aerial_ground'] = True
    if config.get('damage_examples'):
        prepared['damage_examples'] = True
    focus = raw_road.representative_point()
    prepared['center_wgs84'] = [lat + focus.y / ky, lon + focus.x / kx]
    if any(not layer['triangles'] for layer in prepared['layers']):
        raise RuntimeError('Road, sidewalk, or marking geometry is empty.')
    if area_config is not None:
        prepared['area'] = dict(source=area_config['source'], road_paths=len(area_config['roads']),
                                green_areas=len(area_green))
        if official_road is not None:
            prepared['area'].update(road_source='NGII continuous topographic map road boundary polygons',
                                    coastline_source='KHOA national coastline survey',
                                    surveyed_road_features=sum(row['properties']['layer'] == 'road' for row in records),
                                    surveyed_coastline_features=sum(row['properties']['layer'] == 'coastline' for row in records))
        if not reviewed_roadside.is_empty:
            prepared['area']['road_surface_review'] = dict(
                reference=config['reviewed_road_surface']['reference'],
                area_m2=round(reviewed_roadside.area, 2), geometry=mapping(reviewed_roadside))
        if 'road_building_conflicts' in source:
            audit = source['road_building_conflicts']
            prepared['area']['road_building_conflicts'] = dict(excluded=len(audit['excluded']), review=len(audit['review']))
    if 'vegetation' in config:
        half = source['extent_m'] / 2
        boundary = box(-half, -half, half, half)
        vegetation_config = config['vegetation']
        vegetation_exclusion = raw_road
        if refinements is not None:
            annotation = config['aerial_refinements']
            meters_per_pixel = annotation['frame']['width_m'] / annotation['frame']['size_px'][0]
            belt = []
            for x, y, r in annotation['tree_belt_px']:
                point = audit_coordinate(annotation['frame'], (x, y))
                belt.append([*grid_pixel(point), r * meters_per_pixel * ppm])
            vegetation_config = dict(vegetation_config, trees_px=vegetation_config['trees_px'] + belt)
            vegetation_exclusion = unary_union([raw_road, refinements['link'], refinements['parking'], refinements['access']])
        if area_config is not None:
            patches = [dict(name=name, tree_spacing_m=spacing,
                            polygon_px=[grid_pixel(p) for p in polygon.exterior.coords])
                       for name, spacing, polygon in area_green]
            vegetation_config = dict(vegetation_config, patches=vegetation_config['patches'] + patches)
            vegetation_exclusion = unary_union([vegetation_exclusion, *(geometry for _, geometry in area_surfaces)])
        vegetation = prepare_vegetation(vegetation_config, local, vegetation_exclusion, sidewalk, footprint_shapes,
                                        boundary, lon, lat, kx, ky)
        cover = unary_union([shape(item['geometry']) for item in vegetation['patches']])
        prepared['layers'].append(dict(name='VEGETATION_GROUND', triangles=surface_triangles(
            cover, source['background']['terrain']), area_m2=cover.area))
        candidates = []
        for tree in vegetation['trees']:
            point = Point(tree['xy_m'])
            eye = nearest_points(point, sidewalk)[1]
            d = eye.distance(point)
            if 4 <= d <= 13 and tree['placement'] == 'crown_marked_on_aerial':
                candidates.append((abs(d - 7), tree, eye))
        if candidates:
            _, tree, eye = min(candidates, key=lambda item: item[0])
            vegetation['detail_camera'] = dict(eye_xy_m=[eye.x, eye.y], target_id=tree['id'])
        prepared['vegetation'] = vegetation
    if 'traffic' in config:
        driveable = road.difference(refinements['islands']) if refinements is not None else road
        prepared['traffic'] = prepare_traffic(config['traffic'], driveable, sidewalk, centerlines, crossings,
                                              prepared.get('vegetation', {}).get('trees', []))
        if 'official_points' in config:
            points = read_json(ROOT / config['official_points'])
            locations = [row for row in points['features'] if row['properties']['layer'] == 'streetlight']
            measured, alignment, review = prepare_surveyed_lamps(
                locations, projection(lon, lat), footprint_shapes, surfaces, reviewed_roadside)
            prepared['traffic']['lamps'] = measured
            prepared['traffic']['streetlight_review'] = review
            prepared['traffic']['placement_source'] += ' Streetlights use original MOIS coordinates, including those retained for comparison.'
            prepared['area']['point_sources'] = points['sources']
            prepared['area']['streetlights_used'] = len(measured)
            prepared['area']['streetlight_alignment'] = alignment
    if refinements is not None:
        prepared['traffic']['vehicles'].extend(refinements['parked'])
        prepared['refinements'] = dict(
            reference='Aligned VWorld aerial image; outlines and parking stripes are estimates',
            frame=config['aerial_refinements']['frame'], parking_lots=refinements['lots'],
            link_local=mapping(refinements['link']), islands_local=mapping(refinements['islands']),
            parking_local=mapping(refinements['parking']), parking_access_local=mapping(refinements['access']),
            tree_belt_markers=len(config['aerial_refinements']['tree_belt_px']),
        )
        if surface_detail_enabled:
            crossing_gaps = unary_union([line.buffer(1.5) for line in crossings])
            road_edge = sidewalk.boundary.intersection(road.boundary).difference(crossing_gaps)
            island_segments = boundary_segments(refinements['islands'].boundary)
            camera = None
            if annotation.get('detail_camera_px'):
                camera_settings = annotation['detail_camera_px']
                eye = Point(audit_coordinate(frame, camera_settings['eye']))
                safe_sidewalk = sidewalk.buffer(-.4)
                if not safe_sidewalk.is_empty:
                    eye = nearest_points(eye, safe_sidewalk)[1]
                    camera = dict(eye=[eye.x, eye.y], aim=audit_coordinate(frame, camera_settings['aim']))
            prepared['surface_detail'] = dict(
                road_continuations=len(continuations), curb_segments=boundary_segments(road_edge),
                island_curb_segments=island_segments, camera=camera,
            )
    return prepared


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    result = prepare(args.config, args.destination)
    for layer in result['layers']:
        print(layer['name'], round(layer['area_m2'], 1), 'm²', len(layer['triangles']), 'triangles')
