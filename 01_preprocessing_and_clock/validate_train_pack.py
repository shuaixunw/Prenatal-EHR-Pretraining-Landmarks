"""Cloud validator. Refuses sealed/test packs before S6 approval."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pyarrow.parquet as pq
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
def main():
    root=Path(sys.argv[1]).resolve()
    assert root.name in ['train_pack','train_pack_v2'],'Only training packs may be opened by this validator.'
    active=root.parent/'ACTIVE_TRAIN_PACK.json'
    if active.exists():assert root.name==json.loads(active.read_text('utf-8'))['directory'],'Superseded pack; use active version.'
    manifest=json.loads((root/'manifest.json').read_text('utf-8'))
    assert manifest['years']==[2019,2020,2021,2022]
    denied={'pregnancy_id','patient_id','name','姓名','住院号','id','anchor_date','delivery_date','source_report_id','raw_value'}
    for row in manifest['files']:
        p=root/row['file'];assert digest(p)==row['sha256'],p.name
        if 'rows' in row:
            pf=pq.ParquetFile(p);assert pf.metadata.num_rows==row['rows'];assert pf.schema_arrow.names==row['fields'];assert not denied.intersection(row['fields'])
            assert not any('timestamp' in str(f.type) or 'date32' in str(f.type) for f in pf.schema_arrow)
    c=pq.read_table(root/'cohort_split.parquet').to_pandas();assert c.pregnancy_seq.is_unique and c.year.between(2019,2022).all()
    assert c.groupby('mother_seq').split.nunique().le(1).all()
    valid=set(c.pregnancy_seq)
    for file in ['static.parquet','dynamic.parquet','outcomes.parquet']:
        for b in pq.ParquetFile(root/file).iter_batches():
            d=b.to_pandas();assert d.pregnancy_seq.isin(valid).all()
            if 'normalized_value' in d:assert np.isfinite(d.loc[d.value.notna(),'normalized_value']).all()
            if file=='dynamic.parquet':assert d.available_ga_day.ge(d.measurement_ga_day).all() and d.measurement_ga_day.ge(0).all()
    print('PASS: hashes, row counts, schemas, date/identifier-free fields, year lock, maternal groups, numeric consistency.')
if __name__=='__main__':main()
