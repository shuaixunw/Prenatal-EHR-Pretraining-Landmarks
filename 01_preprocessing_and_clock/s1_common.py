"""S1 isolated I/O: no legacy writes and no main-code test-label access."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib,json,sys,re,time
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.dataset as ds
ROOT=Path(__file__).resolve().parents[5]
S1=ROOT/'v025_supp/nc_stages/stages/S1'
LOCAL=S1/'local/build_v1';OUT=S1/'outputs/build_v1';LOG=S1/'logs/build_v1'
for p in [LOCAL,OUT,LOG]:p.mkdir(exist_ok=True,parents=True)
HASHES={}
def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
def sha(path):
    p=Path(path).resolve();h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    result=h.hexdigest();HASHES[p.relative_to(ROOT).as_posix()]=result;return result
def path(rel):
    p=ROOT/rel;sha(p);return p
def put(p,text):
    p=Path(p);assert S1 in p.resolve().parents
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:f.write(text)
def js(p,obj):put(p,json.dumps(obj,ensure_ascii=False,indent=2,default=str))
def parquet(p,d):
    p=Path(p);assert not p.exists();assert S1 in p.resolve().parents
    d.to_parquet(p,index=False,compression='zstd')
def safe_n(n):return '<5' if n<5 else str(int(n))
def table(name,rows):
    d=pd.DataFrame(rows);assert not set(d)&{'pregnancy_id','patient_id','anchor_date','delivery_date'}
    q=d.astype(object).copy()
    for col in d:
        if col.endswith('_n'):
            sm=pd.to_numeric(d[col],errors='coerce').between(0,4);q.loc[sm,col]='<5'
            for k in [col[:-2]+'_pct',col[:-2]+'_rate']:
                if k in q:q.loc[sm,k]='suppressed'
    if 'valid_n' in d:
        n=pd.to_numeric(d.valid_n,errors='coerce')
        for col in ['mean','sd','median','p10','p90','p25','p75']:
            if col in q:q.loc[n.lt(20),col]='suppressed'
        for col in ['p1','p99']:
            if col in q:q.loc[n.lt(100),col]='suppressed'
    with (OUT/name).open('x',encoding='utf-8-sig',newline='') as f:q.to_csv(f,index=False,float_format='%.6g')
    return d
def dev_clock():
    p=path('v025_supp/nc_stages/stages/S1/local/clinical_clock_v2.parquet')
    c=ds.dataset(p).to_table(filter=ds.field('year').isin([2019,2020,2021,2022])).to_pandas()
    assert c.year.le(2022).all();return c
def reference_module():
    import importlib.util
    p=path('processed_data/build_dynamic52.py')
    spec=importlib.util.spec_from_file_location('reference_readonly',p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def log(message):
    print(message,flush=True)
    with (LOG/'progress.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps({'time':now(),'message':message},ensure_ascii=False)+'\n')
def finish(name,extra=None):
    sha(Path(__file__));sha(Path(sys.argv[0]))
    js(LOG/(name+'_manifest.json'),{'created_at':now(),'inputs_and_code_sha256':HASHES,'scope':'development/validation only; no test outcome access',**(extra or {})})
