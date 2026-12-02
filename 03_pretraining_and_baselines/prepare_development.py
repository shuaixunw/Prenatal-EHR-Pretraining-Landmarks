"""Develop/validation-only feature matrices and paired grouped label subsets.

Patient-level outputs are local only; no test files are accessed.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import sys,json,hashlib,datetime,time
import numpy as np,pandas as pd
S=Path(__file__).resolve().parents[1];N=S.parents[1];PACK=N/'stages/S1/packs/train_pack'
sys.path.insert(0,str(N/'stages/S3/runs/l4_resume_20261021/scripts'))
from frozen_labels import derive,HASHES

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,d):
    with p.open('x',encoding='utf-8') as f:json.dump(d,f,ensure_ascii=False,indent=2,default=lambda x:x.item() if hasattr(x,'item') else str(x))

def feature_matrix(c,d,st,names,cut):
    q=st[st.available_ga_day.lt(cut)]
    x=q.pivot(index='pregnancy_seq',columns='feature_index',values='value').reindex(index=c.pregnancy_seq,columns=range(27))
    x.columns=names;x=x.reset_index(drop=True).astype(float)
    h=d[d.measurement_ga_day.lt(cut)&d.available_ga_day.lt(cut)].sort_values(['pregnancy_seq','available_ga_day','feature_index'],kind='stable').copy()
    rows=[]
    for fid in range(52):
        q=h[h.feature_index.eq(fid)].copy();q['t']=q.measurement_ga_day.astype(float);q['t2']=q.t*q.t;q['ty']=q.t*q.value
        g=q.groupby('pregnancy_seq',sort=False)
        z=g.agg(count=('value','size'),first=('value','first'),last=('value','last'),mean=('value','mean'),std=('value','std'),first_measure_day=('t','first'),last_measure_day=('t','last'),first_available_day=('available_ga_day','first'),last_available_day=('available_ga_day','last'),sum_t=('t','sum'),sum_t2=('t2','sum'),sum_ty=('ty','sum'),sum_y=('value','sum'))
        denom=z['count']*z.sum_t2-z.sum_t**2
        z['ols_slope']=(z['count']*z.sum_ty-z.sum_t*z.sum_y)/denom.where(denom.gt(0))
        z['first_last_change']=z['last']-z['first'];z['first_last_interval']=z.last_measure_day-z.first_measure_day
        q['step_change']=g.value.diff();q['step_interval']=g.t.diff()
        last=q.groupby('pregnancy_seq',sort=False).tail(1).set_index('pregnancy_seq')
        z['last_step_change']=last.step_change;z['last_step_interval']=last.step_interval
        z=z.drop(columns=['sum_t','sum_t2','sum_ty','sum_y']).reindex(c.pregnancy_seq)
        z['count']=z['count'].fillna(0);z['missing']=(z['count']==0).astype(float)
        z.columns=[f'd{fid:02d}_{s}' for s in z.columns];rows.append(z.reset_index(drop=True))
    return pd.concat([x]+rows,axis=1).replace([np.inf,-np.inf],np.nan)

def eligible(labels,ep,cut):
    col={'GDM':'gdm_main_24_28','SGA':'sga_china2021','LGA':'lga_china2021','sPTB37':'sptb_37','sPTB34':'sptb_34','HDP':'hdp_documented'}[ep]
    if col not in labels:raise KeyError('Frozen label field unavailable: '+col)
    risk=labels.delivery_ga_day.ge(cut)&labels[col].notna()
    if ep=='GDM':risk&=~(labels.gdm_documented&labels.gdm_documented_document_ga_day.lt(cut));risk&=~labels.ogtt_any_first_abnormal_available_ga_day.lt(cut)
    if ep=='HDP':risk&=~(labels[col].fillna(False)&labels.hdp_documented_document_ga_day.lt(cut))
    return risk.to_numpy(bool),labels[col].fillna(False).astype(int).to_numpy()

def group_draw(mothers,y,fraction,seed):
    # Mother stratum positive if any eligible pregnancy is positive. Round each
    # stratum's mother count; all eligible pregnancies of chosen mothers follow.
    # Actual pregnancy/label fraction and events are explicitly reported.
    if fraction==1:return np.ones(len(y),bool)
    g=pd.DataFrame({'mother':mothers,'y':y}).groupby('mother',sort=True).y.max()
    rng=np.random.default_rng(seed);chosen=[]
    for cls in [0,1]:
        ids=g.index[g.eq(cls)].to_numpy();rng.shuffle(ids)
        chosen.extend(ids[:int(np.floor(len(ids)*fraction+.5))])
    return np.isin(mothers,chosen)

def main():
    started=time.time()
    auth=json.loads((S/'config/authorization_v1.json').read_text())
    assert sha(N/'stages/S1/packs/train_pack.zip')==auth['train_pack_sha256']
    freeze=json.loads((S/'outputs/prereg_freeze_manifest_v1.json').read_text())
    assert all(sha(S/p)==h for p,h in freeze['files'].items())
    c=pd.read_parquet(PACK/'cohort_split.parquet');assert c.year.between(2019,2022).all() and c.pregnancy_seq.is_unique
    assert len(c)==67357 and c.year.le(2021).sum()==49533
    assert set(c.loc[c.year.le(2021),'mother_seq']).isdisjoint(c.loc[c.year.eq(2022),'mother_seq'])
    d=pd.read_parquet(PACK/'dynamic.parquet');st=pd.read_parquet(PACK/'static.parquet')
    dic=json.loads((PACK/'feature_dictionary.json').read_text());names=dic['static']
    labels=derive(PACK,d).set_index('pregnancy_seq').reindex(c.pregnancy_seq).reset_index()
    vm=np.unique(c.loc[c.year.eq(2022),'mother_seq']);np.random.default_rng(5202).shuffle(vm);tm=set(vm[:len(vm)//2])
    partition=np.where(c.year.le(2021),'development',np.where(c.mother_seq.isin(tm),'val_tune','val_cal'))
    c['partition']=partition
    c.to_parquet(S/'local/cohort_partition.parquet',compression='zstd',index=False)
    labels.to_parquet(S/'local/frozen_labels.parquet',compression='zstd',index=False)
    sample_rows=[];risk_rows=[];files=[]
    for week,eps in auth['landmark_endpoints'].items():
        week=int(week);x=feature_matrix(c,d,st,names,week*7)
        fp=S/f'local/features_L{week}.parquet';assert not fp.exists();x.to_parquet(fp,compression='zstd',index=False);files.append(fp)
        for ep in eps:
            risk,y=eligible(labels,ep,week*7)
            np.savez_compressed(S/f'local/risk_{ep}_L{week}.npz',risk=risk,y=y)
            for part in ['development','val_tune','val_cal']:
                ix=risk&(partition==part);risk_rows.append({'endpoint':ep,'landmark':week,'partition':part,'n':int(ix.sum()),'events':int(y[ix].sum()),'mothers':int(c.loc[ix,'mother_seq'].nunique())})
            tr=np.flatnonzero(risk&(partition=='development'));m=c.mother_seq.to_numpy()[tr]
            for frac in [.01,.05,.10,.25,1.]:
                for seed in [4101,4102,4103,4104,4105]:
                    take=group_draw(m,y[tr],frac,seed);rows=tr[take];pos=int(y[rows].sum())
                    path=S/f'local/subset_{ep}_L{week}_f{frac:g}_s{seed}.npy';np.save(path,rows)
                    sample_rows.append({'endpoint':ep,'landmark':week,'fraction':frac,'draw_seed':seed,'n':len(rows),'events':pos,'negative_n':len(rows)-pos,'mothers':int(c.mother_seq.iloc[rows].nunique()),'actual_label_fraction':len(rows)/len(tr),'skip':pos<10 or pos==len(rows),'subset_file':path.name,'subset_sha256':sha(path),'full_labels_identical_draws':frac==1})
        print('DEVELOPMENT_FEATURES_PREPARED',week,len(x),len(x.columns),flush=True)
    pd.DataFrame(sample_rows).to_csv(S/'outputs/label_subsamples.csv',index=False)
    pd.DataFrame(risk_rows).to_csv(S/'outputs/risk_sets.csv',index=False)
    put(S/'outputs/development_preparation_manifest.json',{'created_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'elapsed_seconds':time.time()-started,'scope_years':[2019,2020,2021,2022],'label_code_hashes':HASHES,'script_sha256':sha(Path(__file__)),'features':[{'file':p.name,'sha256':sha(p),'bytes':p.stat().st_size} for p in files],'sampling':'mother grouped, stratified by any positive eligible pregnancy; per-stratum count round-half-up; actual pregnancy fractions reported','partition_seed':5202,'test_accessed':False})

if __name__=='__main__':main()
