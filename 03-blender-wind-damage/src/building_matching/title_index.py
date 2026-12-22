"""Searchable national title-register index; original UTF-8 rows stay authoritative.

No connection to the running texture collector. Heights are deliberately absent
from identity search columns. Duplicate register PKs are retained, never replaced.
"""
import collections, hashlib, json, math, re, sqlite3, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/building_register/2026-09'
OUT = ROOT / 'data/building_matching'
DB = OUT / 'title_register.sqlite3'
RAW = DATA / 'raw/mart_djy_03.txt'
COLUMNS = [c['name'] for c in json.loads((DATA/'schema.json').read_text(encoding='utf-8'))['columns']]
IX = {k:i for i,k in enumerate(COLUMNS)}
ROAD = re.compile(r'(\S+)\s+(\d+)(?:-(\d+))?(?=\s|,|$)')

def norm(v):
    return re.sub(r'\s+', '', str(v or '')).casefold()

def number(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (ValueError, TypeError):
        return None

def pnu(v):
    city,dong,land,bun,ji = (v[IX[k]] for k in ['sigunguCd','bjdongCd','platGbCd','bun','ji'])
    if len(city)!=5 or len(dong)!=5 or land not in ['0','1'] or not bun.isdigit() or not ji.isdigit():
        return None
    if len(bun)>4 or len(ji)>4:return None
    return city+dong+('1' if land=='0' else '2')+bun.zfill(4)+ji.zfill(4)

def road_key(city, name, num):
    parts = str(num or '').split('-')
    if not name or not parts or len(parts)>2 or not all(p.isdigit() for p in parts):return None
    n = str(int(parts[0]))+('-'+str(int(parts[1])) if len(parts)>1 and int(parts[1]) else '')
    return '|'.join([city,norm(name),n])

def row_road(v):
    parts = ROAD.findall(v[IX['newPlatPlc']].split('(')[0])
    if not parts:return None
    name,main,sub=parts[-1]
    return road_key(v[IX['sigunguCd']],name,main+('-'+sub if sub else ''))

def connect():
    db=sqlite3.connect(DB.as_uri()+'?mode=ro',uri=True)
    db.row_factory=sqlite3.Row
    return db

def original(row):
    with RAW.open('rb') as f:
        f.seek(row['source_offset']);v=f.read(row['source_length']).decode('utf-8').rstrip('\r\n').split('|')
    assert len(v)==len(COLUMNS)
    return dict(zip(COLUMNS,v))

def build():
    OUT.mkdir(parents=True,exist_ok=True)
    if DB.exists():
        with connect() as db:
            print('EXISTING_INDEX',db.execute('SELECT count(*) FROM titles').fetchone()[0],flush=True)
        return
    temp=OUT/'title_register.building.sqlite3'
    if temp.exists():raise RuntimeError('An unfinished index exists; inspect it before rebuilding')
    db=sqlite3.connect(temp)
    db.execute('PRAGMA journal_mode=DELETE')
    db.execute('PRAGMA synchronous=NORMAL')
    db.execute('PRAGMA cache_size=-65536')
    db.execute('CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL)')
    db.execute('''CREATE TABLE titles(line_no INTEGER PRIMARY KEY,pk TEXT NOT NULL,pnu TEXT,city TEXT,
        road_key TEXT,bld_name TEXT,dong_name TEXT,approval TEXT,arch_area REAL,total_area REAL,
        source_offset INTEGER NOT NULL,source_length INTEGER NOT NULL)''')
    start=time.monotonic();digest=hashlib.sha256();batch=[];rows=offset=0;invalid_pnu=0
    with RAW.open('rb',buffering=8*1024*1024) as f:
        for line in f:
            digest.update(line);v=line.decode('utf-8').rstrip('\r\n').split('|')
            if len(v)!=77:raise ValueError(f'Unexpected field count at row {rows+1}')
            rows+=1;parcel=pnu(v);invalid_pnu+=parcel is None
            batch.append((rows,v[0],parcel,v[8],row_road(v),norm(v[7]),norm(v[22]),v[60],number(v[26]),number(v[28]),offset,len(line)))
            offset+=len(line)
            if len(batch)>=20000:
                db.executemany('INSERT INTO titles VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',batch);db.commit();batch=[]
            if rows%1000000==0:print('REGISTER_INDEX_ROWS',rows,round(time.monotonic()-start,1),flush=True)
    if batch:db.executemany('INSERT INTO titles VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',batch);db.commit()
    audit=json.loads((DATA/'audit.json').read_text(encoding='utf-8'))
    assert rows==audit['row_count'] and digest.hexdigest()==audit['raw_sha256'] and offset==RAW.stat().st_size
    for name,cols in [('pk','pk'),('pnu','pnu'),('road','road_key'),('identity','city,approval,arch_area'),('name','city,bld_name')]:
        print('BUILDING_INDEX',name,flush=True)
        db.execute(f'CREATE INDEX titles_{name} ON titles({cols})');db.commit()
    duplicates=db.execute('SELECT count(*) FROM (SELECT pk FROM titles GROUP BY pk HAVING count(*)>1)').fetchone()[0]
    meta=dict(rows=rows,source=str(RAW),source_sha256=digest.hexdigest(),source_bytes=offset,
              duplicate_pk_groups=duplicates,unconstructable_pnu_records=invalid_pnu,
              index_columns_exclude_height=True,coordinate_columns_in_source=False,
              seconds=round(time.monotonic()-start,1))
    db.executemany('INSERT INTO metadata VALUES(?,?)',[(k,json.dumps(v,ensure_ascii=False)) for k,v in meta.items()])
    db.commit();assert db.execute('PRAGMA quick_check').fetchone()[0]=='ok';db.close()
    temp.replace(DB)
    (OUT/'title_index_summary.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    print('REGISTER_INDEX_COMPLETE',json.dumps(meta,ensure_ascii=False),flush=True)

if __name__=='__main__':build()
