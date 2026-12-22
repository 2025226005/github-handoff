"""Own and promptly discard dataset intermediates; retain verified final pairs."""
import importlib,json,os,shutil,time
from contextlib import contextmanager
from pathlib import Path
from runtime import write_json,MATCH,result_json_dir

RAW_CACHE_LIMIT=2*1024**3

def safe_remove_tree(target,owner):
    target=Path(target);root=Path(owner).resolve();resolved=target.resolve()
    if resolved==root or not resolved.is_relative_to(root):raise ValueError('Cleanup target escapes its owned folder')
    if target.is_symlink() or (target.exists() and target.is_junction()):raise ValueError('Cleanup will not follow a linked directory')
    if not target.exists():return 0
    total=0
    for directory,dirs,files in os.walk(target,followlinks=False):
        for name in dirs:
            p=Path(directory)/name
            if p.is_symlink() or p.is_junction():raise ValueError('Cleanup will not traverse a linked directory')
        for name in files:
            p=Path(directory)/name
            if p.is_symlink():raise ValueError('Cleanup will not follow a linked file')
            total+=p.stat().st_size
    shutil.rmtree(resolved);return total

@contextmanager
def local_cache(out,source_root):
    """Modules keep the normal generator's cache untouched, only in this process."""
    out=Path(out).resolve();cache=out/'_scratch/cache';cache.mkdir(parents=True,exist_ok=True)
    saved=[]
    for name in ['prepare_region','backdrop','tile_assets','donor_materials']:
        module=importlib.import_module(name);saved.append((module,'CACHE',module.CACHE));module.CACHE=cache
    backdrop=importlib.import_module('backdrop');saved.append((backdrop,'SOURCE_CACHE',backdrop.SOURCE_CACHE));backdrop.SOURCE_CACHE=Path(source_root)
    for name in ['backdrop','tile_assets']:
        module=importlib.import_module(name);saved.append((module,'READ_CACHE',module.READ_CACHE));module.READ_CACHE=next(value for mod,attr,value in saved if mod is module and attr=='CACHE')
    module=importlib.import_module('prepare_region')
    for name,value in [('GIS_CACHE',out/'_scratch/gis'),('GIS_READ_CACHE',MATCH/'national_gis_cache')]:
        saved.append((module,name,getattr(module,name)));setattr(module,name,value)
    try:yield
    finally:
        for module,name,value in reversed(saved):setattr(module,name,value)

def prune_source_cache(root,limit=RAW_CACHE_LIMIT):
    root=Path(root).resolve();marker=root/'DATASET_CACHE_OWNER.json'
    if marker.exists():
        if json.loads(marker.read_text(encoding='utf-8')).get('kind')!='dataset_raw_source_cache_v1':raise ValueError('Unexpected source cache owner')
    elif root.exists() and any(root.iterdir()):
        # A lock file may be created before the owner marker on first use.
        if any(p.name!='.batch.lock' for p in root.iterdir()):raise ValueError('Refusing to clean an unowned source cache')
    root.mkdir(parents=True,exist_ok=True);write_json(marker,dict(kind='dataset_raw_source_cache_v1'))
    files=[]
    for subdir in ['tiles','dem']:
        base=root/'.cache/map3d'/subdir
        if not base.exists():continue
        for p in base.iterdir():
            if p.is_symlink() or not p.resolve().is_relative_to(root):raise ValueError('Source cache file escapes its owner')
            if p.is_file():files.append((p.stat().st_mtime,p.stat().st_size,p))
    remaining=sum(n for _,n,_ in files);removed=0
    for _,size,path in sorted(files):
        if remaining<=limit:break
        path.unlink();remaining-=size;removed+=size
    return dict(removed_bytes=removed,remaining_bytes=remaining,limit_bytes=limit)

def cleanup(out,entry=None,finished=False):
    out=Path(out).resolve();freed=0;pending=[]
    report_path=result_json_dir(out)/'cleanup.json'
    old=json.loads(report_path.read_text(encoding='utf-8')) if report_path.exists() else {}
    # Only this batch's work paths. Never touch final PNGs or nationwide data.
    targets=[out/'_scratch/water',out/'_scratch/gis']
    cache=out/'_scratch/cache'
    targets += [cache/name for name in ['regions','backdrops','tiles','images','donor_surfaces']]
    if entry:
        for relative in entry.get('runs',[]):
            p=(out/relative).resolve()
            if not p.is_relative_to(out/'_scenes'):raise ValueError('Unexpected scene cleanup path')
            targets.append(p)
    if finished:targets+=[out/'_scenes',out/'_scratch']
    for record in old.get('pending',[]):
        p=Path(record['path']).resolve()
        if not any(p==out/d or p.is_relative_to(out/d) for d in ['_scenes','_scratch']):raise ValueError('Pending cleanup path is not a work directory')
        targets.append(p)
    targets=list(dict.fromkeys(targets))
    for target in targets:
        try:freed+=safe_remove_tree(target,out)
        except (PermissionError,OSError) as exc:pending.append(dict(path=str(target),error=type(exc).__name__))
    report=dict(removed_bytes_total=old.get('removed_bytes_total',0)+freed,pending=pending,updated=time.time(),
                final_images_masks_metadata_preserved=True,raw_cache_limit_bytes=RAW_CACHE_LIMIT)
    write_json(report_path,report)
    return report
