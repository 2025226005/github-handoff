"""Persistent spatial/image deduplication across dataset runs, serialized by SQLite."""
import sqlite3,hashlib
from itertools import chain
from pathlib import Path
from PIL import Image
from runtime import read_json,scale

def bounds(lon,lat,size):
    kx,ky=scale(lat);return lon-size/2/kx,lat-size/2/ky,lon+size/2/kx,lat+size/2/ky

def overlaps(a,b):return a[0]<b[2] and a[2]>b[0] and a[1]<b[3] and a[3]>b[1]

def image_hash(path):
    with Image.open(path) as source:rgb=source.convert('RGB')
    return hashlib.sha256(f'RGB:{rgb.width}x{rgb.height}\0'.encode()+rgb.tobytes()).hexdigest()

class Registry:
    def __init__(self,folder):
        self.folder=Path(folder).resolve();self.folder.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(self.folder/'location_registry.sqlite3',timeout=30)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('''CREATE TABLE IF NOT EXISTS locations(owner TEXT,attempt INTEGER,longitude REAL,latitude REAL,size_m REAL,
            west REAL,south REAL,east REAL,north REAL,before_sha TEXT,state TEXT,PRIMARY KEY(owner,attempt))''')
        self.db.execute('CREATE INDEX IF NOT EXISTS location_bounds ON locations(west,east,south,north)')
        self.db.execute('CREATE INDEX IF NOT EXISTS image_hash ON locations(before_sha)');self.db.commit()
    def close(self):self.db.close()
    def conflict(self,lon,lat,size,owner,attempt,before_sha=None):
        west,south,east,north=bounds(lon,lat,size);owner=str(Path(owner).resolve())
        row=self.db.execute('''SELECT owner,attempt FROM locations WHERE NOT(owner=? AND attempt=?)
            AND west<? AND east>? AND south<? AND north>? LIMIT 1''',(owner,attempt,east,west,north,south)).fetchone()
        if row:return 'region_overlap'
        if before_sha and self.db.execute('SELECT 1 FROM locations WHERE before_sha=? AND NOT(owner=? AND attempt=?) LIMIT 1',(before_sha,owner,attempt)).fetchone():return 'duplicate_before_image'
    def claim(self,lon,lat,size,owner,attempt,before_sha=None,state='pending'):
        owner=str(Path(owner).resolve());self.db.execute('BEGIN IMMEDIATE')
        try:
            reason=self.conflict(lon,lat,size,owner,attempt,before_sha)
            if reason:self.db.rollback();return reason
            old=self.db.execute('SELECT before_sha,state FROM locations WHERE owner=? AND attempt=?',(owner,attempt)).fetchone()
            if old and old[1]=='complete' and before_sha and old[0] and old[0]!=before_sha:raise RuntimeError('Completed dataset image hash changed')
            self.db.execute('''INSERT INTO locations VALUES(?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(owner,attempt) DO UPDATE
                SET before_sha=coalesce(excluded.before_sha,locations.before_sha),state=CASE WHEN locations.state='complete' THEN 'complete' ELSE excluded.state END''',
                (owner,attempt,lon,lat,size,*bounds(lon,lat,size),before_sha,state))
            self.db.commit();return None
        except BaseException:self.db.rollback();raise
    def release(self,owner,attempt):
        self.db.execute("DELETE FROM locations WHERE owner=? AND attempt=? AND state='pending'",(str(Path(owner).resolve()),attempt));self.db.commit()
    def import_legacy(self, extra_manifests=()):
        # Read only previous dataset records. Existing images are never removed.
        manifests=chain(self.folder.glob('wind_damage_*/manifest.json'),self.folder.glob('regional_wind_*/manifest.json'),extra_manifests)
        for file in manifests:
            dataset=file.parent.parent.resolve() if file.parent.name=='json' else file.parent.resolve()
            data=read_json(file);owner=str(dataset)
            for pair in data.get('pairs',[]):
                attempt=pair.get('attempt',int(pair['id']))
                if self.db.execute('SELECT 1 FROM locations WHERE owner=? AND attempt=?',(owner,attempt)).fetchone():continue
                metadata=(dataset/pair['metadata']).resolve()
                if not metadata.is_relative_to(dataset):raise ValueError('Legacy metadata path escapes dataset')
                m=read_json(metadata)
                before=(dataset/m['files']['before']).resolve()
                if not before.is_relative_to(dataset):raise ValueError('Legacy image path escapes dataset')
                digest=m.get('before_pixels_sha256') or (image_hash(before) if before.is_file() else None)
                size=m.get('coverage_size_m',data['config']['size_m'])
                # Legacy runs may already overlap each other. Keep all their
                # extents as exclusions without altering the old datasets.
                self.db.execute('INSERT OR IGNORE INTO locations VALUES(?,?,?,?,?,?,?,?,?,?,?)',
                    (owner,attempt,pair['longitude'],pair['latitude'],size,*bounds(pair['longitude'],pair['latitude'],size),digest,'complete'))
        self.db.commit()
