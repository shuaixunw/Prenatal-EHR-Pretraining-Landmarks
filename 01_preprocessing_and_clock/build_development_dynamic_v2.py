"""Develop/validate only. Streaming archive scan, local provenance, fixed cleaning."""
from s1_common import *
from cleaning_rules_v2 import clean_candidates,daily_merge,RULE_VERSION
from collections import Counter
BASE_LOCAL=LOCAL
LOCAL=S1/'local/build_v2';OUT=S1/'outputs/build_v2'
LOCAL.mkdir(exist_ok=False);OUT.mkdir(exist_ok=False)
import s1_common as io
io.OUT=OUT
c=pd.read_parquet(BASE_LOCAL/'development_mapping.parquet')
assert c.year.le(2022).all()
features=json.loads(path('processed_data/config/dynamic52_dictionary.json').read_text('utf-8'))['features']
fmap={f['feature_id']:i for i,f in enumerate(features)}
source=path('processed_data/cohorts/dynamic52_84927_long.parquet')
spool=LOCAL/'dynamic_spool';spool.mkdir(exist_ok=False)
writers={};reasons=Counter();lineage=None
columns=['pregnancy_id','feature_id','standard_value','raw_value','raw_unit','event_time','available_time','count_in_default_view','outside_reference_range','time_basis','numeric_value','parse_status','unit_status','event_id','source_file','source_csv_row']
filterexpr=ds.field('pregnancy_id').isin(c.pregnancy_id.tolist())
scanner=ds.dataset(source).scanner(filter=filterexpr,columns=columns,batch_size=300000)
meta=c[['pregnancy_id','pregnancy_seq','anchor_date','delivery_date']].set_index('pregnancy_id')
for batch in scanner.to_batches():
    d=batch.to_pandas().join(meta,on='pregnancy_id',validate='many_to_one')
    d['feature_index']=d.feature_id.map(fmap).astype('int16')
    d=clean_candidates(d)
    for key,n in d.exclusion_reason.value_counts().items():reasons[key]+=int(n)
    d=d[d.exclusion_reason.eq('retained')].copy()
    if len(d)==0:continue
    provenance=d[['event_id','source_file','source_csv_row','pregnancy_seq','feature_index','measurement_ga_day','available_ga_day']]
    t=pa.Table.from_pandas(provenance,preserve_index=False)
    if lineage is None:lineage=pq.ParquetWriter(LOCAL/'dynamic_provenance.parquet',t.schema,compression='zstd')
    lineage.write_table(t)
    keep=['pregnancy_seq','feature_index','measurement_ga_day','available_ga_day','value','flags']
    d['bucket']=d.pregnancy_seq%32
    for bucket,sub in d.groupby('bucket'):
        t=pa.Table.from_pandas(sub[keep],preserve_index=False)
        if bucket not in writers:writers[bucket]=pq.ParquetWriter(spool/f'b{bucket:02d}.parquet',t.schema,compression='zstd')
        writers[bucket].write_table(t)
for writer in writers.values():writer.close()
if lineage:lineage.close()
log('Development/validation raw-value filtering complete; merging same-day measurements.')
merged_writer=None;counts=np.zeros(len(c),np.int64);seqpos=pd.Series(np.arange(len(c)),index=c.pregnancy_seq)
coverage={lm:np.zeros((len(c),52),bool) for lm in [14,20,24]}
normal_acc=[];affected=0;removed=0;conflicts=0;rows=0
trainseq=set(c.loc[c.year.le(2021),'pregnancy_seq'])
for p in sorted(spool.glob('*.parquet')):
    d=pd.read_parquet(p);merged=daily_merge(d)
    affected+=int(merged.loc[merged.contributing_records.gt(1),'contributing_records'].sum())
    removed+=len(d)-len(merged);conflicts+=int(merged.distinct_values.gt(1).sum());rows+=len(merged)
    positions=merged.pregnancy_seq.map(seqpos).to_numpy(dtype=int);np.add.at(counts,positions,1)
    for lm,seen in coverage.items():
        ok=merged.available_ga_day.lt(lm*7)&merged.measurement_ga_day.lt(lm*7)
        seen[positions[ok],merged.loc[ok,'feature_index'].to_numpy(dtype=int)]=True
    fit=merged[merged.pregnancy_seq.isin(trainseq)]
    for f,sub in fit.groupby('feature_index'):
        v=sub.value.to_numpy(dtype=float);normal_acc.append(dict(feature_index=int(f),n=len(v),sum=float(v.sum()),sumsq=float(np.square(v).sum())))
    t=pa.Table.from_pandas(merged,preserve_index=False)
    if merged_writer is None:merged_writer=pq.ParquetWriter(LOCAL/'dynamic_clean.parquet',t.schema,compression='zstd')
    merged_writer.write_table(t)
if merged_writer:merged_writer.close()
normal=[]
acc=pd.DataFrame(normal_acc)
for i,f in enumerate(features):
    a=acc[acc.feature_index.eq(i)];n=int(a.n.sum());s=a['sum'].sum();ss=a.sumsq.sum();mean=s/n if n else None;sd=float(np.sqrt(max(ss/n-mean**2,0))) if n else None
    normal.append(dict(feature_index=i,feature_id=f['feature_id'],n=n,mean=mean,sd=sd,fit_years=[2019,2020,2021],fit_basis='daily medians; all antenatal pregnancy measurements of development years; no clipping'))
js(LOCAL/'dynamic_standardization.json',normal)
coverage_rows=[]
for lm,seen in coverage.items():
    for year,mask in [('all_2019_2022',np.ones(len(c),bool))]+[(str(y),c.year.eq(y).to_numpy()) for y in range(2019,2023)]:
        for i,f in enumerate(features):
            n=int(seen[mask,i].sum());coverage_rows.append(dict(year=year,landmark=lm,feature_id=f['feature_id'],denominator_n=int(mask.sum()),covered_n=n,covered_pct=100*n/mask.sum()))
table('coverage_usable_values.csv',coverage_rows)
table('dynamic_cleaning_counts.csv',[dict(reason=k,records_n=v) for k,v in reasons.items()]+[dict(reason='same_day_merge_contributing_records',records_n=affected),dict(reason='same_day_merge_rows_removed',records_n=removed),dict(reason='same_day_conflicting_groups',records_n=conflicts),dict(reason='final_daily_medians',records_n=rows)])
lengths=[]
for lm in [0,14,20,24]:
    if lm==0:a=counts
    else:
        a=np.zeros(len(c),np.int64)
        for b in pq.ParquetFile(LOCAL/'dynamic_clean.parquet').iter_batches(columns=['pregnancy_seq','available_ga_day','measurement_ga_day']):
            q=b.to_pandas();q=q[q.available_ga_day.lt(lm*7)&q.measurement_ga_day.lt(lm*7)];np.add.at(a,q.pregnancy_seq.map(seqpos).to_numpy(dtype=int),1)
    lengths.append(dict(landmark='whole_pregnancy' if lm==0 else lm,valid_n=len(a),mean=float(np.mean(a)),median=float(np.median(a)),p90=float(np.quantile(a,.9)),p99=float(np.quantile(a,.99))))
table('sequence_lengths.csv',lengths)
dictionary=[]
for i,f in enumerate(features):
    dictionary.append({**f,'feature_index':i,'model_input_enabled':normal[i]['n']>0,'unit_inference':'named RI/S-D indices: dimensionless by mathematical definition, only missing-unit exact numeric values; all other fields require explicit units; no majority/magnitude inference','cleaning_rule_version':RULE_VERSION,'new_clock':'clinical_clock_v2'})
js(OUT/'dynamic_feature_dictionary.json',{'features':dictionary,'flags':{'1':'report-time proxy measurement','2':'named dimensionless Doppler ratio, fixed semantic unit inference','4':'outside prior engineering reference (retained, no clipping)','8':'same-day merged','16':'different same-day values','32':'mean sac diameter from exactly three explicit-unit dimensions'},'strict_duplicates':'archive count_in_default_view=False removed','daily_median_availability':'latest contributing report, not earliest sample; conservative at landmark boundaries'})
finish('dynamic_v2',{'raw_value_reasons':dict(reasons),'daily_rows':rows,'test_records_loaded':False})
log('Development/validation dynamic cleaning, coverage, sequence lengths and train-only scaling complete.')
