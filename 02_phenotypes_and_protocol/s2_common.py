"""Development-only S2 I/O. Never imports S1 I/O or opens sealed data."""
from pathlib import Path
from datetime import datetime
import hashlib,json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow.dataset as ds
ROOT=Path(__file__).resolve().parents[5]
S2=Path(__file__).resolve().parents[1]
S1=S2.parent/'S1'
PACK=S1/'packs/train_pack'
OUT=S2/'outputs'
LOCAL=S2/'local'
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def stamp():return datetime.now().astimezone().isoformat()
def write_json(p,d):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(d,f,ensure_ascii=False,indent=2)
def count(n):return '<5' if int(n)<5 else str(int(n))
def pct(n,d):return 'NA' if not d else ('suppressed' if n<5 or d-n<5 else f'{100*n/d:.3f}')
def aggregate_csv(name,rows):
    d=pd.DataFrame(rows)
    for c in d:
        if c.endswith('_n'):d[c]=d[c].map(lambda v:count(v) if pd.notna(v) else 'NA')
    d.to_csv(OUT/name,index=False,encoding='utf-8-sig',mode='x')
def development():
    c=pd.read_parquet(PACK/'cohort_split.parquet')
    assert c.year.between(2019,2022).all() and c.pregnancy_seq.is_unique
    o=pd.read_parquet(PACK/'outcomes.parquet')
    assert o.year.between(2019,2022).all() and set(o.pregnancy_seq)==set(c.pregnancy_seq)
    return c,o
