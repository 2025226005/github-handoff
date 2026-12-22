"""Screen local aerial roof projections; never claim semantic alignment from pixels.

The checks are conservative visual heuristics, not a roof/occlusion classifier.
Review-needed images stay available. Only unusable samples use neutral material.
"""
import math, shutil
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageOps
from shapely.geometry import box, shape
from runtime import write_json
from donor_materials import roof_group

LABELS={'usable':'사용 가능 · 기초 검사', 'review':'검토 필요', 'unusable':'사용 불가'}
COLORS={'usable':'#26ab86','review':'#e6a123','unusable':'#e15353'}
LIMITATION='윤곽 일치·촬영 시점·실제 지붕/나무/파손 여부는 자동 확인하지 않았습니다. 어두움·녹색은 가림의 확정 판정이 아닙니다.'

def roof_uv(x,y,extent):
    """Blender UV, bottom-left origin; same registration as the aerial ground."""
    return x/extent+.5,y/extent+.5

class AerialRoofs:
    def __init__(self,image,extent):
        self.path=Path(image);self.image=Image.open(self.path).convert('RGB');self.extent=extent

    def crop(self,poly,pad=0):
        w,h=self.image.size;e=self.extent;x0,y0,x1,y1=poly.bounds
        bounds=(max(0,math.floor((x0/e+.5)*w)-pad),max(0,math.floor((.5-y1/e)*h)-pad),
                min(w,math.ceil((x1/e+.5)*w)+pad),min(h,math.ceil((.5-y0/e)*h)+pad))
        if bounds[2]<=bounds[0] or bounds[3]<=bounds[1]:return None,None,bounds
        image=self.image.crop(bounds);mask=Image.new('L',image.size,0);draw=ImageDraw.Draw(mask)
        parts=list(poly.geoms) if poly.geom_type=='MultiPolygon' else [poly]
        def pixels(ring):return [((x/e+.5)*w-bounds[0],(.5-y/e)*h-bounds[1]) for x,y in ring.coords]
        for part in parts:
            if part.geom_type!='Polygon':continue
            draw.polygon(pixels(part.exterior),fill=255)
            for ring in part.interiors:draw.polygon(pixels(ring),fill=0)
        return image,mask,bounds

    def assess(self,poly,height,properties):
        e=self.extent;coverage=poly.intersection(box(-e/2,-e/2,e/2,e/2)).area/max(poly.area,1e-9)
        image,mask,_=self.crop(poly);reasons=[];fatal=[];metrics={'footprint_coverage':round(coverage,4),
            'output_grid_m_per_pixel':[e/self.image.width,e/self.image.height]}
        if coverage<.999999:fatal.append('건물 윤곽 일부가 영상 범위 밖에 있음')
        if image is None:
            fatal.append('영상 범위에 해당하는 픽셀 없음');pixels=0
        else:
            array=np.array(image);selected=np.array(mask)>0;pixels=int(selected.sum())
            if pixels:
                rgb=array[selected].astype(float);gray=cv2.cvtColor(array,cv2.COLOR_RGB2GRAY)
                inside=cv2.erode(selected.astype('uint8'),np.ones((3,3),np.uint8))>0
                dark=float((gray[selected]<45).mean());green=float(((rgb[:,1]>rgb[:,0]*1.15)&(rgb[:,1]>rgb[:,2]*1.1)&(rgb[:,1]>50)).mean())
                contrast=float(gray[selected].std());lap=cv2.Laplacian(gray,cv2.CV_32F)
                sharp=float(lap[inside].var()) if inside.any() else 0.
                metrics.update(dark_pixel_fraction=round(dark,4),green_dominant_fraction=round(green,4),
                               grayscale_std=round(contrast,3),laplacian_variance=round(sharp,3))
                if dark>.35:reasons.append('어두운 픽셀 비율이 높음 · 그림자 또는 어두운 재질 확인')
                if green>.25:reasons.append('녹색 계열 픽셀 비율이 높음 · 수목 또는 녹색 지붕 확인')
                if contrast<5 or sharp<8:reasons.append('명암 변화 또는 선명도가 낮음 · 단색 지붕일 수도 있음')
            if min(image.size)<4 or pixels<16:fatal.append('지붕을 표현할 픽셀이 지나치게 적음')
            elif min(image.size)<32 or pixels<1024:reasons.append('지붕 표본 픽셀 수가 적음')
        if height>15:reasons.append('15m 초과 건물 · 사진 속 지붕 위치 밀림 확인 필요')
        status='unusable' if fatal else ('review' if reasons else 'usable')
        metrics['sampled_roof_pixels']=pixels
        group=roof_group(properties.get('roofCdNm',''))
        color={'concrete':[.45,.47,.46],'metal':[.52,.55,.57],'tile':[.34,.16,.10],'slate':[.30,.32,.33]}.get(group,[.40,.43,.45])
        return dict(source='neutral_roof_material' if fatal else 'local_aerial_projection',image=None if fatal else str(self.path),
            extent_m=e,quality=status,quality_label=LABELS[status],reasons=fatal+reasons,metrics=metrics,
            semantic_alignment_checked=False,capture_date_checked=False,limitation=LIMITATION,
            neutral_material_group=group,neutral_color=color,geometry='flat or original roof; rooftop equipment depth not reconstructed')

def export_review(prepared,out):
    """Portable source image plus footprint overlay and per-building audit crops."""
    out=Path(out);e=prepared['extent_m']+70;source=prepared['background']['original_aerial_image']
    candidates=[r for r in prepared['buildings'] if r.get('roof_appearance')]
    if not candidates:return False
    aerial=AerialRoofs(source,e);shutil.copyfile(source,out/'roof_aerial_source.png')
    overview=aerial.image.copy();draw=ImageDraw.Draw(overview);font=ImageFont.load_default(size=18)
    review_dir=out/'roof_review';review_dir.mkdir(exist_ok=True);rows=[]
    for i,r in enumerate(candidates,1):
        poly=shape(r['footprint']);a=r['roof_appearance'];color=COLORS[a['quality']];w,h=aerial.image.size
        parts=list(poly.geoms) if poly.geom_type=='MultiPolygon' else [poly]
        for part in parts:
            if part.geom_type!='Polygon':continue
            for ring in [part.exterior,*part.interiors]:
                draw.line([((x/e+.5)*w,(.5-y/e)*h) for x,y in ring.coords],fill=color,width=3)
        p=poly.representative_point();draw.text(((p.x/e+.5)*w,(.5-p.y/e)*h),str(i),font=font,fill='white',stroke_width=2,stroke_fill='black')
        image,mask,_=aerial.crop(poly,pad=10)
        if image is None:image=Image.new('RGB',(128,128),'#dddddd');mask=Image.new('L',image.size,0)
        image.save(review_dir/f'{i:04d}_source.png');mask.save(review_dir/f'{i:04d}_footprint.png')
        preview=image.copy();arr=np.array(mask);edges=cv2.morphologyEx(arr,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))>0
        rgb=np.array(preview);rgb[edges]=[int(color[j:j+2],16) for j in (1,3,5)];preview=Image.fromarray(rgb)
        preview=ImageOps.contain(preview,(600,420),Image.Resampling.LANCZOS);preview.save(review_dir/f'{i:04d}_overlay.png')
        rows.append(dict(number=i,building_id=r['building_id'],geometry_kind=r['geometry_kind'],
            review=a,source_image=f'roof_review/{i:04d}_source.png',footprint_mask=f'roof_review/{i:04d}_footprint.png',preview=f'roof_review/{i:04d}_overlay.png'))
    overview.save(out/'roof_review_overview.png');write_json(out/'roof_review.json',dict(buildings=rows,limitation=LIMITATION,
        status_policy='review images remain projected; unusable images use neutral roof material; fully textured native roofs remain unchanged',
        thresholds=dict(min_coverage=.999999,unusable_pixels=16,unusable_short_side_px=4,review_pixels=1024,review_short_side_px=32,
                        review_dark_fraction=.35,review_green_fraction=.25,review_height_m=15,review_gray_std=5,review_laplacian_variance=8)))
    return True
