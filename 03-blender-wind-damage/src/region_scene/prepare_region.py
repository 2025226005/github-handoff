"""Prepare a bounded building scene: GIS footprints + titles + original tiles.

Existing national jobs remain stopped. Only requested catalog bounds are read.
"""
import math,json,sqlite3,time,shutil
from collections import Counter
from pathlib import Path
from runtime import ROOT,CACHE,MATCH,source_snapshot,key,read_json,write_json,projection,scale
import numpy as np
from shapely.geometry import shape,mapping,box
from shapely import make_valid,constrained_delaunay_triangles
from shapely.ops import transform,unary_union
from shapely.strtree import STRtree
from title_index import connect,original,road_key
from gis_client import GisClient
from match_pilot import spatial_candidates,identity_candidates,select_spatial_identity
from model_geometry import ecef_origin
from tile_assets import Assets,material_image
from donor_materials import Donors,borrow
from backdrop import prepare as prepare_backdrop,Terrain
from roof_imagery import AerialRoofs
GIS_CACHE=None
GIS_READ_CACHE=None
BUILDING_GROUND_RGB = (140, 134, 123)  # Warm concrete gray, #8C867B.
ROOFPRINT_CLEANUP_MARGIN_M = 4.0
BUILDING_DIMENSION_POLICY = 'register_height_preferred_v1'

def extrusion(poly,ground,height):
    from shapely.geometry.polygon import orient
    parts=list(poly.geoms) if poly.geom_type=='MultiPolygon' else [poly];result=[]
    for part in parts:
        if part.geom_type!='Polygon':continue
        part=orient(part,sign=1)
        for triangle in constrained_delaunay_triangles(part).geoms:
            coords=list(triangle.exterior.coords)[:3]
            if (coords[1][0]-coords[0][0])*(coords[2][1]-coords[0][1])-(coords[1][1]-coords[0][1])*(coords[2][0]-coords[0][0])<0:coords.reverse()
            result.append(dict(vertices=[[x,y,ground+height] for x,y in coords],kind='roof'))
        for ring in [part.exterior,*part.interiors]:
            points=list(ring.coords)
            for (x0,y0),(x1,y1) in zip(points,points[1:]):
                result.append(dict(vertices=[[x0,y0,ground],[x1,y1,ground],[x1,y1,ground+height],[x0,y0,ground+height]],kind='facade'))
    return result

def clean_ground(backdrop,basics,size,folder):
    """Remove baked intact rooftops beneath synthetic buildings in both views."""
    from PIL import Image,ImageDraw
    import cv2
    image=np.array(Image.open(backdrop/'vworld_reference.png').convert('RGB'));h,w=image.shape[:2];extent=size+70
    mask=Image.new('L',(w,h),0);draw=ImageDraw.Draw(mask)
    for poly in basics:
        geometry=poly.buffer(2)
        parts=list(geometry.geoms) if geometry.geom_type=='MultiPolygon' else [geometry]
        for part in parts:
            coords=[((x/extent+.5)*w,(.5-y/extent)*h) for x,y in part.exterior.coords];draw.polygon(coords,fill=255)
    array=np.array(mask);clean=cv2.inpaint(image,array,8,cv2.INPAINT_TELEA)
    path=folder/'ground_rooftops_inpainted.png';Image.fromarray(clean).save(path)
    return str(path)


def tint_building_ground(prepared, output):
    """Remove visible aerial roof edges and tint the ground inside modeled buildings."""
    from PIL import Image, ImageDraw
    import cv2

    background = prepared['background']
    if not background.get('building_roofprints_inpainted'):
        return prepared
    buildings = [row for row in prepared['buildings'] if not row.get('above_ground_model_excluded')]
    footprints = [shape(row['footprint']) for row in buildings]
    coverage = unary_union(footprints)
    if coverage.is_empty:
        return prepared

    extent = prepared['extent_m'] + 70
    with Image.open(background['image']) as source:
        image = np.array(source.convert('RGB'))
    height, width = image.shape[:2]
    def pixels(ring):
        return [((x / extent + .5) * width, (.5 - y / extent) * height) for x, y in ring.coords]

    def raster(geometry):
        mask = Image.new('L', (width, height))
        draw = ImageDraw.Draw(mask)
        for polygon in getattr(geometry, 'geoms', (geometry,)):
            if polygon.geom_type != 'Polygon' or polygon.is_empty:
                continue
            draw.polygon(pixels(polygon.exterior), fill=255)
            for hole in polygon.interiors:
                draw.polygon(pixels(hole), fill=0)
        return np.array(mask)

    cadastral = raster(coverage)
    modeled = raster(unary_union([footprint for row, footprint in zip(buildings, footprints) if not row.get('native')]))
    for row in buildings:
        for mesh in row.get('native', {}).get('meshes', []):
            if not mesh['faces']:
                continue
            xy = np.asarray(mesh['vertices'])[:, :2]
            xy = np.rint((xy * (width / extent, -height / extent)) + (width / 2, height / 2)).astype(np.int32)
            for face in mesh['faces']:
                cv2.fillConvexPoly(modeled, xy[np.asarray(face)], 255)

    # Use the photo's own surrounding pixels for the strip outside the mesh.
    roofprints = cv2.bitwise_or(cadastral, modeled)
    rx, ry = (math.ceil(ROOFPRINT_CLEANUP_MARGIN_M * span / extent) for span in (width, height))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rx + 1, 2 * ry + 1))
    cleanup = cv2.dilate(roofprints, kernel)
    if cleanup.any() and not cleanup.all():
        image = cv2.inpaint(image, cleanup, 8, cv2.INPAINT_TELEA)

    # Keep the concrete tint inside both the official footprint and the mesh.
    coverage_px = cv2.bitwise_and(cadastral, modeled)
    inside = coverage_px > 0
    if inside.any():
        # Fade inward at the boundary and use fine brightness variation in the fill.
        opacity = (cv2.distanceTransform(coverage_px, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[inside] / 2).clip(0, 1)
        random = np.random.default_rng(int(prepared['cache_key'][:8], 16))
        tone = np.asarray(BUILDING_GROUND_RGB) + random.integers(-3, 4, (inside.sum(), 1))
        image[inside] = np.rint(image[inside] * (1 - opacity[:, None]) + tone * opacity[:, None]).astype('uint8')
    texture_path = Path(output) / 'ground_rooftops_concrete.png'
    Image.fromarray(image).save(texture_path)
    return {**prepared, 'background': {**background, 'image': str(texture_path),
                                      'building_ground_base_color': '#8C867B',
                                      'roofprint_cleanup_margin_m': ROOFPRINT_CLEANUP_MARGIN_M,
                                      'roofprint_cleanup_pixels': int(np.count_nonzero(cleanup))}}


def prepare(lon,lat,size,offline=False,*,read_cache=None):
    started=time.monotonic();snapshot=source_snapshot();signature=key(dict(lon=lon,lat=lat,size=size,sources=snapshot))
    folder=CACHE/'regions'/signature;folder.mkdir(exist_ok=True,parents=True);file=folder/'prepared.json'
    if not file.exists() and read_cache is not None:
        prior=Path(read_cache)/'regions'/signature/'prepared.json'
        if prior.is_file():file=prior
    if file.exists():
        result=apply_register_dimensions(read_json(file))
        return result,dict(region_cache_hit=True,network_model_tiles=0,decoded_images=0,preparation_seconds=round(time.monotonic()-started,3))
    project=projection(lon,lat);kx,ky=scale(lat);bounds=[lon-size/2/kx,lat-size/2/ky,lon+size/2/kx,lat+size/2/ky]
    roi=box(-size/2,-size/2,size/2,size/2)
    backdrop=prepare_backdrop(lon,lat,size,offline);terrain=Terrain(backdrop)
    roof_aerial=AerialRoofs(backdrop/'vworld_reference.png',size+70)
    basic=read_json(backdrop/'buildings.geojson')['features']
    basic=[f for f in basic if make_valid(transform(project,shape(f['geometry']))).intersects(roi)]
    groups={}
    for f in basic:
        ident=str(f['properties'].get('bd_mgt_sn') or f.get('id') or key(f));groups.setdefault(ident,[]).append(f)
    basic=[dict(fs[0],geometry=mapping(unary_union([make_valid(shape(f['geometry'])) for f in fs])),source_part_ids=[f.get('id') for f in fs]) for fs in groups.values()]
    basics=[make_valid(transform(project,shape(f['geometry']))) for f in basic];bt=STRtree(basics)
    # Reuse existing paginated grid responses when present, and request only the
    # grid cells touched by this region when missing.
    gis_cache=GIS_CACHE or MATCH/'national_gis_cache'
    client=GisClient(gis_cache,offline=offline);detail={};pages=[]
    for ix in range(math.floor(bounds[0]/.004),math.floor(bounds[2]/.004)+1):
        for iy in range(math.floor(bounds[1]/.004),math.floor(bounds[3]/.004)+1):
            if GIS_READ_CACHE:
                for old in Path(GIS_READ_CACHE).glob(f'g{ix}_{iy}_detail_p*.json'):
                    dest=Path(gis_cache)/old.name
                    if not dest.exists():shutil.copyfile(old,dest)
            cell=client.window('LT_C_BLDGINFO',[ix*.004,iy*.004,(ix+1)*.004,(iy+1)*.004],f'g{ix}_{iy}_detail')
            pages+=cell['pages']
            for f in cell['features']:
                if make_valid(transform(project,shape(f['geometry']))).intersects(roi):detail[f['bridge_key']]=f
    detailed=list(detail.values());detail_geoms=[make_valid(transform(project,shape(f['geometry']))) for f in detailed];dt=STRtree(detail_geoms)
    register=connect();gis_links=[]
    for f,poly in zip(detailed,detail_geoms):
        overlap=[r for r in spatial_candidates(poly,basics,bt) if r['iou']>=.5 or r['model_coverage']>=.8]
        parcels=set();roads=set();cities=set()
        for r in overlap:
            p=basic[r['index']]['properties'];mg=str(p.get('bd_mgt_sn') or '')
            if len(mg)>=19 and mg[:19].isdigit():parcels.add(mg[:19]);cities.add(mg[:5])
            road=road_key(mg[:5],p.get('rd_nm'),p.get('buld_no'))
            if road:roads.add(road)
        candidates,status,selected=identity_candidates(register,f['properties'],parcels,roads,cities)
        gis_links.append(dict(register=original(selected) if selected else None,candidates=candidates[:10],status=status,
                              feature_id=f.get('id'),properties=f['properties'],bridge_key=f['bridge_key']))
    master=[]
    for index,(feature,poly) in enumerate(zip(basic,basics)):
        decision=select_spatial_identity(spatial_candidates(poly,detail_geoms,dt),gis_links,detail_geoms)
        p=feature['properties'];mg=str(p.get('bd_mgt_sn') or feature.get('id') or index)
        title=decision['register'];candidates=[];method=decision['method'];status=decision['status']
        if title is None and len(mg)>=19:
            parcel=register.execute('SELECT * FROM titles WHERE pnu=?',(mg[:19],)).fetchall()
            road=road_key(mg[:5],p.get('rd_nm'),p.get('buld_no'))
            roads=register.execute('SELECT * FROM titles WHERE road_key=?',(road,)).fetchall() if road else []
            pool={r['pk']:r for r in parcel or roads}
            if parcel and roads:pool={r['pk']:r for r in parcel if r['pk'] in {a['pk'] for a in roads}}
            candidates=list(pool)
            if len(pool)==1:title=original(next(iter(pool.values())));method='unique_basic_footprint_address';status='strong_candidate'
        props={}
        ranked=spatial_candidates(poly,detail_geoms,dt)
        if ranked and (ranked[0]['iou']>=.5 or ranked[0]['model_coverage']>=.8):props.update(detailed[ranked[0]['index']]['properties'])
        if title:props.update(title)
        floors=number(props.get('grndFlrCnt')) or number(p.get('gro_flo_co')) or number(props.get('grnd_flr'))
        height=number(props.get('heit'))
        if height is not None and height>0:height_source='register_recorded'
        elif number(props.get('height')) and number(props.get('height'))>0:height=float(props['height']);height_source='GIS_attribute'
        elif floors and floors>0:height=floors*3.1;height_source='floor_count_times_3_1m_assumption'
        else:height=3.1;height_source='one_floor_assumption'
        underground_only=bool(title and number(title.get('grndFlrCnt'))==0 and (number(title.get('ugrndFlrCnt')) or 0)>0)
        master.append(dict(building_id=mg,geometry_wgs84=feature['geometry'],footprint=mapping(poly),properties=props,
            register=title,register_pk=title['mgmBldrgstPk'] if title else None,registry_identity_status=status,
            registry_match_method=method,registry_candidate_pks=candidates,estimated_height_m=height,height_source=height_source,
            above_ground_model_excluded=underground_only,exclusion_reason='underground_only_register_candidate' if underground_only else None))
    register.close()
    catalog=sqlite3.connect((MATCH/'model_catalog.sqlite3').as_uri()+'?mode=ro',uri=True)
    urls=[r[0] for r in catalog.execute('SELECT url FROM tiles WHERE is_leaf=1 AND east>=? AND west<=? AND north>=? AND south<=?',(bounds[0],bounds[2],bounds[1],bounds[3]))];catalog.close()
    if len(urls)>2000:raise ValueError('Requested region needs over 2000 detailed tiles; use a smaller region')
    # Add known cached original LoD1 sources if their actual model footprints
    # intersect this region. This does not claim nationwide LoD1 coverage.
    old=read_json(MATCH.parent/'building_height_comparison/model_footprints.json')
    for model in old:
        if model['source_kind'] not in ['lod1','parent']:continue
        # Old cache origin is explicitly recorded by its extraction pipeline.
        oldpoly=shape(model['footprint'])
        def convert(x,y,z=None):
            try:return [(129.1701+v/91109.60367692978-lon)*kx for v in x],[(35.16046+v/110943.51573771262-lat)*ky for v in y]
            except TypeError:return (129.1701+x/91109.60367692978-lon)*kx,(35.16046+y/110943.51573771262-lat)*ky
        if transform(convert,oldpoly).intersects(roi):urls.append(model['source_url'])
    urls=sorted(set(urls));assets=Assets(offline);donors=Donors();models=[];model_errors=[]
    origin,axes=ecef_origin(lon,lat,0)
    try:
        for i,url in enumerate(urls):
            try:tile=assets.tile(url)
            except Halt:raise
            except Exception as exc:
                model_errors.append(dict(source_url=url,error_type=type(exc).__name__,reason=str(exc)[:180]));continue
            src_origin,src_axes=ecef_origin(*tile['origin_wgs84'])
            for m in tile['models']:
                def transform_xy(x,y,z=None):
                    array=np.column_stack([np.atleast_1d(x),np.atleast_1d(y),np.zeros_like(np.atleast_1d(x))])
                    result=(array@src_axes+src_origin-origin)@axes.T
                    return (result[:,0],result[:,1]) if hasattr(x,'__iter__') else (float(result[0,0]),float(result[0,1]))
                poly=make_valid(transform(transform_xy,shape(m['footprint'])))
                if not poly.intersects(roi):continue
                meshes=[]
                for mesh in m['meshes']:
                    vertices=(np.array(mesh['vertices'])@src_axes+src_origin-origin)@axes.T
                    meshes.append(dict(mesh,vertices=vertices.tolist()))
                models.append(dict(source_url=url,batch_id=m['batch_id'],source_model_key=url+'#'+str(m['batch_id']),
                    footprint=poly,meshes=meshes,materials=tile['gltf']['materials'],gltf_textures=tile['gltf']['textures'],
                    local_images=tile['local_images'],attributes=m['attributes'],origin_wgs84=tile['origin_wgs84']))
            if i%20==0:print('REGION_SOURCE_TILES',i+1,'/',len(urls),flush=True)
        source_polys=[m['footprint'] for m in models];st=STRtree(source_polys);used={};buildings=[]
        for target,poly in zip(master,basics):
            hits=spatial_candidates(poly,source_polys,st);chosen=None
            # Deduplicate alternative LOD versions by their source MODEL_ID/TD_ID.
            ranked=[];seen=set()
            for hit in hits:
                m=models[hit['index']];ident=m['attributes'].get('MODEL_ID') or m['attributes'].get('TD_ID') or m['source_model_key']
                if ident in seen:continue
                seen.add(ident);ranked.append(hit)
            if ranked:
                best=ranked[0];margin=best['iou']-(ranked[1]['iou'] if len(ranked)>1 else 0)
                if best['iou']>=.55 and margin>=.12:chosen=models[best['index']]
            target['source_candidates']=[dict(source_model_key=models[h['index']]['source_model_key'],iou=h['iou']) for h in ranked[:3]]
            ground=terrain.ground(poly);target['ground_z_m']=ground
            if chosen is None and target['above_ground_model_excluded']:
                target['geometry_kind']='no_above_ground_fallback_generated';target['texture_kind']='not_applicable';buildings.append(target);continue
            if chosen and chosen['source_model_key'] not in used:
                minimum=min(v[2] for mesh in chosen['meshes'] for v in mesh['vertices']);maximum=max(v[2] for mesh in chosen['meshes'] for v in mesh['vertices'])
                shift=ground-minimum
                native=dict(chosen);native.pop('footprint');native['meshes']=[dict(me,vertices=[[v[0],v[1],v[2]+shift] for v in me['vertices']]) for me in chosen['meshes']]
                target['native']=native;target['geometry_kind']='vworld_original';target['geometry_identity_status']='automatic_footprint_candidate'
                target['above_ground_model_excluded']=False
                target['vertical_translation_m']=shift;target['model_vertical_extent_m']=maximum-minimum;used[chosen['source_model_key']]=target['building_id']
                textured=[bool(material_image(assets.tile(chosen['source_url']),me['material']) and me.get('uv') is not None) for me in chosen['meshes']]
                has_texture=any(textured);target['untextured_mesh_parts']=sum(not v for v in textured)
                target['texture_kind']='vworld_original_atlas' if has_texture else 'needs_borrowed_appearance'
            else:
                target['geometry_kind']='footprint_extrusion';target['geometry_identity_status']='no_unique_original_model_link; not proof of VWorld absence'
                target['texture_kind']='needs_borrowed_appearance';target['roof_shape']='flat_approximation_not_in_registry'
            target['borrowed_appearance']=None
            original_texture_kind=target['texture_kind']
            if target['texture_kind']=='needs_borrowed_appearance' or target.get('untextured_mesh_parts',0)>0:
                x0,y0,x1,y1=poly.bounds
                for candidate in donors.candidates(target['properties'],poly.area,x1-x0,y1-y0,target.get('model_vertical_extent_m',target['estimated_height_m']),chosen['source_model_key'] if chosen else None):
                    try:appearance=borrow(assets,candidate)
                    except Halt:raise
                    except Exception as exc:
                        target.setdefault('donor_failures',[]).append(dict(model=candidate['model_key'],error=type(exc).__name__));continue
                    if appearance:
                        target['borrowed_appearance']=appearance;target['texture_kind']='vworld_original_plus_borrowed' if target['texture_kind']=='vworld_original_atlas' else 'borrowed_rectified_surfaces';break
                if target['borrowed_appearance'] is None:target['texture_kind']='vworld_original_atlas_with_untextured_parts' if original_texture_kind=='vworld_original_atlas' else 'untextured_neutral_fallback'
            if target['geometry_kind']=='footprint_extrusion':target['fallback_surfaces']=extrusion(poly,ground,target['estimated_height_m'])
            # Preserve all genuinely textured native faces. The aerial replaces
            # donor roof repetition only on fallback/untextured roof faces.
            if target['geometry_kind']=='footprint_extrusion' or target.get('untextured_mesh_parts',0)>0:
                target['roof_appearance']=roof_aerial.assess(poly,target.get('model_vertical_extent_m',target['estimated_height_m']),target['properties'])
            buildings.append(target)
        ground_image=clean_ground(backdrop,basics,size,folder)
        ground_mesh=terrain.mesh(size+70)
        buffers=[p.buffer(2) for p in basics];ground_tree=STRtree(buffers)
        from shapely.geometry import Point
        for vertex in ground_mesh['vertices']:
            point=Point(vertex[0],vertex[1])
            for i in ground_tree.query(point,predicate='intersects'):
                vertex[2]=buildings[int(i)].get('ground_z_m',vertex[2]);break
        result=dict(version=snapshot['pipeline'],cache_key=signature,origin_wgs84=[lon,lat],extent_m=size,
                    source_snapshot=snapshot,bounds_wgs84=bounds,buildings=buildings,
                    background=dict(folder=str(backdrop),image=ground_image,original_aerial_image=str(backdrop/'vworld_reference.png'),
                                    building_roofprints_inpainted=True,DSM_building_bumps_flattened=True,
                                    terrain=ground_mesh,vertical_origin_m=terrain.origin,
                                    accuracy='Copernicus DSM approximate graphical ground; individual source meshes rigidly translated to inferred local ground'),
                    source_tile_count=len(urls),source_tile_errors=model_errors,GIS_pages=pages,
                    original_geometry_preferred=True,nationwide_workers_started=False,
                    native_catalog_scope='Downloaded LoD4 catalog plus previously cached LoD1 sources; not all nationwide LoD1')
        result=apply_register_dimensions(result)
        write_json(file,result)
        metrics=dict(region_cache_hit=False,network_model_tiles=assets.network_tiles,model_tile_cache_hits=assets.cache_hits,
                     decoded_images=assets.decoded_images,preparation_seconds=round(time.monotonic()-started,3))
        return result,metrics
    finally:assets.close();donors.close()

def number(value):
    try:result=float(value);return result if math.isfinite(result) else None
    except (TypeError,ValueError):return None


def positive(value):
    result = number(value)
    return result if result is not None and result > 0 else None


def apply_register_dimensions(prepared):
    """Use the height of a uniquely linked title record as the Z reference."""
    if prepared.get('building_dimension_policy') == BUILDING_DIMENSION_POLICY:
        return prepared
    counts = Counter(row['register_pk'] for row in prepared['buildings']
                     if row.get('register_pk') and not row.get('above_ground_model_excluded'))
    rows = []
    for base in prepared['buildings']:
        if base.get('above_ground_model_excluded') or 'estimated_height_m' not in base:
            rows.append(base)
            continue
        row = dict(base)
        footprint = shape(row['footprint'])
        west, south, east, north = footprint.bounds
        register = row.get('register') or {}
        registered = positive(register.get('heit'))
        pk = row.get('register_pk')
        original_height = positive(row.get('model_vertical_extent_m'))
        register_to_native = registered / original_height if registered and original_height else None
        if not registered:
            status = 'no_positive_register_height'
        elif row.get('registry_identity_status') not in {'strong_candidate', 'reviewed_anchor'} or not pk:
            status = 'register_match_unconfirmed'
        elif counts[pk] != 1:
            status = 'register_shared_by_multiple_buildings'
        elif register_to_native is not None and not .5 <= register_to_native <= 2:
            status = 'register_native_height_conflict'
        else:
            status = 'applied'

        if row.get('geometry_kind') == 'vworld_original' and original_height is not None:
            height, source = original_height, 'vworld_original'
            if status == 'applied':
                height, source = registered, 'register_recorded'
                factor = height / original_height
                if not math.isclose(factor, 1, abs_tol=1e-9):
                    ground = row['ground_z_m']
                    native = row['native']
                    row['native'] = {**native, 'meshes': [
                        {**mesh, 'vertices': [[x, y, ground + (z-ground)*factor] for x, y, z in mesh['vertices']]}
                        for mesh in native['meshes']
                    ]}
                row['model_vertical_extent_m'] = height
        else:
            height = row['estimated_height_m']
            source = row['height_source']
            if status == 'applied':
                height, source = registered, 'register_recorded'
            elif source == 'register_recorded':
                properties = row['properties']
                gis_height = positive(properties.get('height'))
                gis_floors = positive(properties.get('grnd_flr'))
                if gis_height is not None:
                    height, source = gis_height, 'GIS_attribute'
                elif gis_floors is not None:
                    height, source = gis_floors * 3.1, 'floor_count_times_3_1m_assumption'
                else:
                    height, source = 3.1, 'one_floor_assumption'
            if height != row['estimated_height_m']:
                row['fallback_surfaces'] = extrusion(footprint, row['ground_z_m'], height)
            row['estimated_height_m'] = height

        row['effective_height_source'] = source
        row['building_dimensions'] = dict(
            height_m=height, height_source=source, native_source_height_m=original_height,
            native_vertical_scale=height/original_height if original_height is not None else None,
            register_to_native_height_ratio=register_to_native,
            registered_height_m=registered, register_height_status=status,
            footprint_span_xy_m=[east-west, north-south], footprint_area_m2=footprint.area,
            registered_building_area_m2=positive(register.get('archArea')),
        )
        rows.append(row)
    return {**prepared, 'buildings': rows, 'building_dimension_policy': BUILDING_DIMENSION_POLICY}
