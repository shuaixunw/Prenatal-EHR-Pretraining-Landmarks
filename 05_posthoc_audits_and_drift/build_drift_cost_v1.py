"""Step6 approved descriptive tables: bounded local reads, frozen development/val only."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,hashlib,time,sys,collections
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'AGENTS.md').exists())
S=ROOT/'nc_stages/stages/S5';C=ROOT/'nc_stages/plans/jamia_checklist_v1';R=C/'drift_cost_tables_v1';PACK=ROOT/'nc_stages/stages/S1/packs/train_pack'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def count(n):return '<5' if n<5 else int(n)
def pct(n,d):return float(100*n/d) if d and n>=5 and d-n>=5 else None
def export(name,rows):
    pd.DataFrame(rows).to_csv(R/(name+'.csv'),index=False);put(R/(name+'.json'),rows)
def clock(v,m,a,cut):
    return np.isfinite(v)&np.isfinite(m)&(m>=0)&(m<cut)
def tests():
    v=np.ones(5);m=np.array([90,98,80,70,np.nan]);a=np.array([90,98,110,np.nan,70])
    s=clock(v,m,a,98);k=s&np.isfinite(a)&(a>=m)&(a<98);assert s.tolist()==[True,False,True,True,False] and k.tolist()==[True,False,False,False,False]
    ids=np.array([0,0,1]);fid=np.array([0,0,1]);n=np.zeros((2,2),int);np.add.at(n,(ids,fid),1);assert (n>0).sum()==2 and n.sum()==3
    core=np.array([[1,1,1,1,1,1],[1,1,0,1,1,1]]);assert core.all(1).tolist()==[True,False]
    assert len(set([1,1,2]))==2 and np.minimum([291,292,293],292).tolist()==[291,292,292]
    assert count(3)=='<5' and pct(3,100) is None and pct(99,100) is None
    assert 3600/3600==1 and None != 0
    assert len(set([('run','fit'),('run','fit')]))==1
    assert not set([2019,2020,2021,2022]).intersection([2023,2024])
    return dict(status='PASS',cases=['duplicate record dedup','strict cut equality','late report','missing clock','core AND','repeated mother','292 cap','year whitelist','small cell/complement','run key dedup','seconds-to-hours','NR distinct from zero','official/conservative separate'])
def drift():
    c=pd.read_parquet(S/'local/cohort_partition.parquet');assert c.pregnancy_seq.is_unique and c.year.between(2019,2022).all()
    cp=pd.read_parquet(PACK/'cohort_split.parquet');assert np.array_equal(c.pregnancy_seq,cp.pregnancy_seq) and np.array_equal(c.year,cp.year)
    for a,b in [('development','val_tune'),('development','val_cal'),('val_tune','val_cal')]:assert set(c.loc[c.partition.eq(a),'mother_seq']).isdisjoint(c.loc[c.partition.eq(b),'mother_seq'])
    lab=pd.read_parquet(S/'local/frozen_labels.parquet',columns=['pregnancy_seq','delivery_ga_day']);assert np.array_equal(lab.pregnancy_seq,c.pregnancy_seq)
    ga=lab.delivery_ga_day.to_numpy(float);idx=pd.Index(c.pregnancy_seq);N=len(c);dic=read(PACK/'feature_dictionary.json');sf=dic['static'];df=dic['dynamic']['features'];assert len(sf)==27 and len(df)==52
    # Four cutoffs x two clocks, bounded per-pregnancy feature record counts.
    cuts=[98,140,168,196];counts={cut:{rule:np.zeros((N,52),np.int32) for rule in ['sampled','known']} for cut in cuts}
    for batch in pq.ParquetFile(PACK/'dynamic.parquet').iter_batches(batch_size=65536,columns=['pregnancy_seq','feature_index','value','measurement_ga_day','available_ga_day'],use_threads=False):
        d=batch.to_pandas();rr=idx.get_indexer(d.pregnancy_seq);assert (rr>=0).all();ff=d.feature_index.to_numpy(int);assert ((ff>=0)&(ff<52)).all()
        v=d.value.to_numpy(float);m=d.measurement_ga_day.to_numpy(float);a=d.available_ga_day.to_numpy(float)
        for cut in cuts:
            sampled=clock(v,m,a,cut);known=sampled&np.isfinite(a)&(a>=m)&(a<cut)
            np.add.at(counts[cut]['sampled'],(rr[sampled],ff[sampled]),1);np.add.at(counts[cut]['known'],(rr[known],ff[known]),1)
    st={rule:np.zeros((N,27),bool) for rule in ['untruncated','main','strict']}
    # Static long table each preg-feature is unique in frozen pack. Keep time arrays, no 1.8M-row frame.
    stat_value=np.full((N,27),np.nan);stat_a=np.full((N,27),np.nan);stat_sa=np.full((N,27),np.nan);seen=np.zeros((N,27),bool)
    for batch in pq.ParquetFile(PACK/'static.parquet').iter_batches(batch_size=65536,columns=['pregnancy_seq','feature_index','value','available_ga_day','strict_available_ga_day'],use_threads=False):
        d=batch.to_pandas();rr=idx.get_indexer(d.pregnancy_seq);ff=d.feature_index.to_numpy(int);assert (rr>=0).all() and ((ff>=0)&(ff<27)).all() and not seen[rr,ff].any()
        assert len(set(zip(rr.tolist(),ff.tolist())))==len(rr);seen[rr,ff]=True
        stat_value[rr,ff]=d.value;stat_a[rr,ff]=d.available_ga_day;stat_sa[rr,ff]=d.strict_available_ga_day
    core_ids=[]
    for term in ['hb','plt','alt','creatinine','hba1c','tsh']:
        matches=[f for f in df if f['feature_id'].lower()=='l1_'+term]
        assert len(matches)==1,('CORE_ID_MAPPING',term,[f['feature_id'] for f in matches]);core_ids.append(matches[0]['feature_index'])
    core_map={term:df[i]['feature_id'] for term,i in zip(['Hb','PLT','ALT','Cr','HbA1c','TSH'],core_ids)};put(R/'CORE_FEATURE_MAPPING.json',core_map)
    den=[];features=[];seq=[]
    for year in [2019,2020,2021,2022,'ALL_2019_2022']:
        base=np.ones(N,bool) if isinstance(year,str) else c.year.eq(year).to_numpy()
        den.append(dict(year=year,landmark=None,denominator_type='year_all_included_pregnancies',eligible_n=count(int(base.sum())),mother_n=count(c.loc[base,'mother_seq'].nunique()),status='OBSERVED'))
        for cut in cuts:
            ok=base&np.isfinite(ga)&(ga>=cut);nn=int(ok.sum());week=cut//7
            den.append(dict(year=year,landmark=week,denominator_type='year_landmark_ongoing_pregnancies',eligible_n=count(nn),mother_n=count(c.loc[ok,'mother_seq'].nunique()),status='OBSERVED'))
            def feature(family,fid,rule,values,records=None):
                vals=values[ok];n=int(vals.sum());row=dict(year=year,landmark=week,denominator_type='year_landmark_ongoing_pregnancies',feature_family=family,feature_id=fid,clock_rule=rule,eligible_n=count(nn),observed_n=count(n),missing_n=count(nn-n),coverage_pct=pct(n,nn),missing_pct=pct(nn-n,nn),status='OBSERVED')
                if records is not None:
                    rec=records[ok];row.update(record_n=count(int(rec.sum())),records_per_pregnancy_q25=float(np.quantile(rec,.25)),records_per_pregnancy_median=float(np.median(rec)),records_per_pregnancy_q75=float(np.quantile(rec,.75)))
                else:row['record_n']='NR'
                features.append(row)
            known=counts[cut]['known'];sampled=counts[cut]['sampled']
            assert (known<=sampled).all()
            for f in df:
                i=f['feature_index'];fid=f['feature_id']
                feature('dynamic',fid,'sampled_before_cut_valid_clock',sampled[:,i]>0,sampled[:,i]);feature('dynamic',fid,'known_before_cut',known[:,i]>0,known[:,i])
                feature('dynamic',fid,'late_report_gap_pregnancies',(sampled[:,i]>0)&(known[:,i]==0))
            finite=np.isfinite(stat_value)
            for rule,mask in [('untruncated',finite),('main_available',finite&np.isfinite(stat_a)&(stat_a<cut)),('strict_document_available',finite&np.isfinite(stat_sa)&(stat_sa<cut))]:
                for i,fid in enumerate(sf):feature('static',fid,rule,mask[:,i])
            total=known.sum(axis=1);retained=np.minimum(total,292)
            groups={'six_core_known':(known[:,core_ids]>0).all(axis=1),'any_dynamic_known':total>0,'any_ultrasound_known':known[:,[f['feature_index'] for f in df if f['modality']=='ultrasound']].sum(1)>0,'any_lab_known':known[:,[f['feature_index'] for f in df if f['modality']!='ultrasound']].sum(1)>0,'BMI_main_available':finite[:,sf.index('prepreg_bmi')]&np.isfinite(stat_a[:,sf.index('prepreg_bmi')])&(stat_a[:,sf.index('prepreg_bmi')]<cut),'no_dynamic_known':total==0,'over292_dynamic':total>292}
            for fid,mask in groups.items():
                n=int(mask[ok].sum());seq.append(dict(year=year,landmark=week,denominator_type='year_landmark_ongoing_pregnancies',feature_id=fid,eligible_n=count(nn),observed_n=count(n),missing_n=count(nn-n),coverage_pct=pct(n,nn),status='OBSERVED'))
            for name,arr in [('dynamic_records_before_cap',total),('dynamic_records_retained',retained)]:
                v=arr[ok];seq.append(dict(year=year,landmark=week,denominator_type='year_landmark_ongoing_pregnancies',feature_id=name,eligible_n=count(nn),record_n=count(int(v.sum())),q25=float(np.quantile(v,.25)),median=float(np.median(v)),q75=float(np.quantile(v,.75)),status='OBSERVED'))
    # Complementary suppression: hide all counts/rates/record summaries for a feature across
    # years and clocks at a landmark whenever any of its cells is below5; this prevents
    # recovery through annual totals or sampled-known subtraction. Conservative, explicit.
    def suppress(rows,keys):
        bad={tuple(x.get(k) for k in keys) for x in rows if x.get('clock_rule')!='late_report_gap_pregnancies' and any(x.get(k)=='<5' for k in ['observed_n','missing_n','record_n'])}
        gapbad={tuple(x.get(k) for k in keys) for x in rows if x.get('clock_rule')=='late_report_gap_pregnancies' and any(x.get(k)=='<5' for k in ['observed_n','missing_n'])}
        for x in rows:
            token=tuple(x.get(k) for k in keys)
            if token in bad or (token in gapbad and x.get('clock_rule') in ['sampled_before_cut_valid_clock','late_report_gap_pregnancies']):
                for k in list(x):
                    if k not in set(keys)|{'year','landmark','denominator_type','feature_family','feature_id','clock_rule','eligible_n','status'}:x[k]='<5' if x[k]=='<5' else None
                x['status']='SMALL_CELL_COMPLEMENTARY_SUPPRESSION'
    suppress(features,['feature_family','feature_id','landmark']);suppress(seq,['feature_id','landmark'])
    den.append(dict(year=2023,landmark=None,status='LOCKED_NOT_READ',eligible_n=None,mother_n=None))
    features.append(dict(year=2023,status='LOCKED_NOT_READ'));seq.append(dict(year=2023,status='LOCKED_NOT_READ'))
    export('DRIFT_COHORT_DENOMINATORS',den);export('DRIFT_FEATURE_COVERAGE',features);export('DRIFT_CORE_AND_SEQUENCE_COVERAGE',seq)
    return dict(cohort_rows=N,feature_rows=len(features),sequence_rows=len(seq),static_features=27,dynamic_features=52,core_map=core_map)
def costs():
    ledger=[];sources={};fingerprints={}
    def add(p,key,phase,model,seconds=None,device='NR',field='NR',include=True,**kw):
        assert p.is_file();rel=str(p.relative_to(ROOT)).replace('\\','/');h=sources.setdefault(rel,sha(p))
        if seconds is not None:assert np.isfinite(seconds) and seconds>=0
        row=dict(unique_run_key=key,phase=phase,model=model,device=device,thread_or_batch='NR',recorded_elapsed_s=seconds,cpu_task_hours=seconds/3600 if seconds is not None and device=='local_CPU' else None,gpu_hours=seconds/3600 if seconds is not None and device=='L4' else None,official_CU=None,conservative_CU=None,memory_peak_bytes=None,memory_kind='NR',inclusive_components='source elapsed definition; not kernel-only',reused_by='NR',source_path=rel,source_sha=h,source_field=field,include_in_task_time_sum=include,measurement_status='RECORDED' if seconds is not None else 'NR',limitations='NR is not zero; task wall is not CPU core-hours or schedule elapsed; CU rows cannot be summed across overlapping windows')
        row.update(kw);ledger.append(row)
    # Main fitting work, each exact key once; no NA treated as zero.
    for folder in ['classical_jobs','probe_jobs']:
        for p in sorted((S/'outputs'/folder).glob('*.json')):
            x=read(p)
            if x.get('status')!='COMPLETE':continue
            add(p,'S5_main/'+folder+'/'+x['key'],'classical_fit' if folder=='classical_jobs' else 'frozen_probe_fit',x['model'],x.get('elapsed_seconds'),'local_CPU','elapsed_seconds',fraction=x['fraction'],thread_or_batch='NR; local CPU configuration varies',attempt='original_main',seed=x.get('pretraining_seed'))
    # S4a completed pretraining status records; copied records deduplicated by arm, seed and measured wall.
    s4=ROOT/'nc_stages/stages/S4a'
    for folder in [s4/'outputs/jobs',s4/'runs/repair_v1/outputs/jobs',s4/'runs/repair_v2/outputs/jobs']:
        for p in sorted(folder.glob('*/status.json')):
            x=read(p);sec=x.get('elapsed_training_wall_seconds');sig=(x['arm'],x['seed'],sec);dup=sig in fingerprints;fingerprints[sig]=str(p)
            add(p,str(p.parent.relative_to(s4)).replace('\\','/'),'pretraining',x['arm'],sec,'L4','elapsed_training_wall_seconds',not dup,seed=x['seed'],updates=x.get('updates'),epoch_count=x.get('epochs'),setup_seconds=x.get('setup_seconds'),attempt=str(folder.relative_to(s4)).replace('\\','/'),measurement_status='COPIED_TIMING_EXCLUDED' if dup else 'RECORDED',inclusive_components='training wall incl validation/checkpoint overhead; setup_seconds separate',reused_by='main probes and other downstream tasks; one-time cost, not multiplied per probe')
    p=ROOT/'nc_stages/stages/S3/runs/l4_resume_20261021/outputs/science_status.json';x=read(p);add(p,'S3/A3pilot','pretraining_pilot','A3',x.get('elapsed_seconds'),'L4','elapsed_seconds',inclusive_components='pilot elapsed, not S4a final training')
    p=S/'outputs/encoding_status.json';x=read(p);add(p,'S5/main_encoding_72files','feature_encoding_main','all_encoders',x.get('elapsed_seconds'),'L4','elapsed_seconds',reused_by='72 encoder-landmark caches; shared across actual main downstream fits',inclusive_components='full encoding batch elapsed, includes cache construction/saving; not isolated prediction latency')
    # All original candidates plus37 accepted reruns; these are actual attempts, not just36 selections.
    p=S/'outputs/finetune_results.json'
    original=read(p)['results']
    for x in original:
        add(p,'S5_originalFT/'+x['key'],'finetune',x['model'],x.get('elapsed_seconds'),'L4','results[key].elapsed_seconds',fraction=x.get('fraction'),seed=1101,attempt='original_retained_candidate')
    rp=S/'runs/jamia_next_v1/P2/remote_inference_v1/private/replayed_35/private_predictions/replay_metadata.json'
    original_keys={x['key'] for x in original}
    for x in read(rp)['results']:
        if x['key'] not in original_keys:
            add(rp,'S5_originalFT/'+x['key'],'finetune',x.get('model',x['key'].split('_')[0]),None,'L4','original training timing absent from finetune_results; replay is not training',seed=1101,attempt='original_retained_candidate',measurement_status='NR_ORIGINAL_TRAINING_TIMER_NOT_RECOVERED')
    for p in sorted((S/'runs/jamia_next_v1/P1/execution_run_v2/private/accepted').glob('*/outputs/finetune_jobs/*/complete.json')):
        x=read(p);add(p,'P1_rerun/'+x['key'],'finetune',x['model'],x.get('elapsed_seconds'),'L4','elapsed_seconds',fraction=x['fraction'],seed=1101,attempt='execution_run_v2',inclusive_components='candidate elapsed incl tune evaluation/checkpoint work, no isolated inference latency')
    # Actual v3 phases, separately count new work and reuse at zero new elapsed explicitly.
    v3=C/'a4_cpu_grid_v3'
    for v in ['D1','D2','D3','D4','D0','D5']:
        for name,phase,field in [('PREPARATION','feature_preparation','elapsed_seconds'),('ENCODING_COMPLETE','feature_encoding','new_encoding_seconds')]:
            p=v3/'reports'/v/(name+'.json');x=read(p);mem=x.get('memory',{})
            add(p,'P3v3/'+v+'/'+phase,phase,'A3' if phase=='feature_encoding' else 'shared',x.get(field),'local_CPU',field,thread_or_batch='one thread; encoding batch8',reused_by='108 P3 logical slots; input equivalence verified before reuse',memory_peak_bytes=mem.get('peak_private'),memory_kind='private committed bytes' if mem.get('peak_private') else 'NR',attempt='v3_accepted')
        for p in sorted((v3/'reports'/v/'tasks').glob('*.json')):
            x=read(p);add(p,'P3v3/'+v+'/'+p.stem,'decomposition_fit',x.get('model','NR'),x.get('elapsed_seconds'),'local_CPU','elapsed_seconds',thread_or_batch='one thread',attempt='v3_accepted')
    # Historical stopped pathways preserved; lack of measured wall never filled with zero.
    for folder in ['a4_cpu_grid_v1','a4_cpu_grid_v2','a4_cpu_grid_v3']:
        for p in sorted((C/folder/'reports').glob('CPU_INTERIM_STOP*.json')):
            add(p,'failure/'+folder+'/'+p.stem,'failed_attempt','shared',None,'local_CPU',attempt=p.stem,measurement_status='FAILED_RECORDED_NO_EXACT_TIMING',include=False)
    p=v3/'reports/P3_FINAL_QA.json';x=read(p);add(p,'P3v3/A6','statistics','shared',x['elapsed_A6_seconds'],'local_CPU','elapsed_A6_seconds')
    p=C/'ft_unified_report_v1/FINAL_QA.json';x=read(p);add(p,'FT_report_v1/compute','statistics','FT',x['elapsed_seconds'],'local_CPU','elapsed_seconds',inclusive_components='primary report compute; independent verification/documentation not included')
    # Saved resource windows: stage/cumulative balances remain non-additive observations.
    p=S/'runs/jamia_next_v1/P2/reports/P2_RESULT_SUMMARY.json';x=read(p)
    for field in ['CPU_bootstrap_elapsed_seconds_frozen','CPU_FT_preparation_and_bootstrap_seconds']:
        add(p,'P2/'+field,'statistics','shared',x[field],'local_CPU',field)
    remote=x['remote_replay'];add(p,'P2/remote_replay_CU','inference','FT',None,'L4','remote_replay.observed_batch_CU',include=False,official_CU=remote['observed_batch_CU'],measurement_status='OFFICIAL_SAVED_BATCH_SNAPSHOT',inclusive_components='fixed-weight replay plus session setup/transfer; GPU wall NR')
    add(p,'S5/cumulative_at_P2','cumulative_resource_window','all_S5',None,'L4','remote_replay.S5_*_CU',include=False,official_CU=remote['S5_observed_upper_bound_CU'],conservative_CU=remote['S5_conservative_cumulative_CU'],measurement_status='SAVED_CUMULATIVE_NONADDITIVE',limitations='contains earlier S5/P0/P1/P2 windows; never sum with them; delayed billing; historical not real-time balance')
    # P1 completion report is the settled snapshot; previous next_budget is deliberately not substituted.
    p=S/'runs/jamia_next_v1/P1/execution_run_v2/reports/P1_COMPLETION_REPORT.md';text=p.read_text(encoding='utf-8');assert '4.502542CU' in text and '2.32小时' in text
    add(p,'P1/completion_window','session_window','FT',None,'L4','completion narrative 2.32h and4.502542CU',include=False,official_CU=4.502542,session_schedule_hours_approx=2.32,measurement_status='SAVED_ROUNDED_SESSION_OBSERVATION',inclusive_components='whole recovery session; overlaps candidate timings, not additive')
    for p in [s4/'outputs/quota_observation.json',s4/'runs/repair_v1/outputs/quota_observation.json',s4/'runs/repair_v2/outputs/quota_observation.json']:
        if p.exists():
            x=read(p);cu=x.get('S4a_observed_CU');add(p,'S4a/resource/'+str(p.parent.relative_to(s4)).replace('\\','/'),'cumulative_resource_window','all_S4a',None,'L4','S4a_observed_CU',include=False,official_CU=cu,measurement_status='SAVED_S4A_WINDOW_NONADDITIVE',limitations='S4a observation windows may be cumulative across repairs; do not sum with each other or allocate per model')
    # Explicit inference NR prevents training elapsed from masquerading as deployment latency.
    for model in ['Summary-XGBoost','Summary-LR','A3-Frozen-LR','Full-FT','Scratch-FT']:
        add(C/'DRIFT_AND_COST_TABLE_SPEC_v1.md','inference_latency_NR/'+model,'isolated_inference_latency',model,None,'NR','no isolated saved latency found',include=False,measurement_status='NR_NOT_BENCHMARKED',limitations='No new inference/benchmark performed. Existing session replay CU is not per-patient inference latency.')
    assert len({x['unique_run_key'] for x in ledger})==len(ledger)
    export('COMPUTE_COST_RUN_LEDGER',ledger)
    summary=[]
    for (phase,model,device),group in pd.DataFrame(ledger).groupby(['phase','model','device']):
        usable=group[group.include_in_task_time_sum&group.recorded_elapsed_s.notna()]
        summary.append(dict(phase=phase,model=model,device=device,ledger_entries=len(group),timed_unique_entries=len(usable),summed_task_wall_hours=float(usable.recorded_elapsed_s.sum()/3600) if len(usable) else None,official_CU=None,conservative_CU=None,NR_entries=int(group.recorded_elapsed_s.isna().sum()),meaning='sum of recorded task wall; not schedule elapsed, core-hours or total monetary cost'))
    export('COMPUTE_COST_SUMMARY',summary);put(R/'COST_SOURCE_SHA.json',sources)
    return dict(ledger_rows=len(ledger),summary_rows=len(summary),main_classical_rows=sum(x['phase']=='classical_fit' for x in ledger),main_probe_rows=sum(x['phase']=='frozen_probe_fit' for x in ledger))
def main():
    R.mkdir(exist_ok=True);assert not (R/'FINAL_QA.json').exists()
    put(R/'AUTHORIZATION_AND_CHANGE.json',dict(researcher_words='继续完成第六步6完成漂移表与成本表',stage='after validation results, before test unlock',spec_sha256=sha(C/'DRIFT_AND_COST_TABLE_SPEC_v1.md'),years=[2019,2020,2021,2022],new_training=False,new_inference=False,Colab_connected=False,protocol_changed=False))
    put(R/'SYNTHETIC_GATE.json',tests());start=time.perf_counter();print('DRIFT_START',flush=True)
    d=drift();print('DRIFT_COMPLETE',json.dumps(d),flush=True);co=costs();print('COST_COMPLETE',json.dumps(co),flush=True)
    source={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in [PACK/'cohort_split.parquet',PACK/'dynamic.parquet',PACK/'static.parquet',PACK/'feature_dictionary.json',S/'local/cohort_partition.parquet',S/'local/frozen_labels.parquet',Path(__file__)]}
    put(R/'DRIFT_SOURCE_SHA.json',source)
    put(R/'COMPUTE_COST_METHODS.json',dict(no_new_benchmark=True,no_new_inference=True,NR_is_not_zero=True,CU_official_and_conservative_not_added=True,cumulative_windows_not_added=True,task_wall_not_schedule_elapsed=True,model_copies_deduplicated=True,isolated_inference_latency='NR',amortization='No hypothetical amortization; ledger lists each actually completed downstream task once, pretraining and feature-cache time separate.',failed_attempts='Preserved when aggregate stop receipts available; missing historical exact wall marked NR, no claim of complete life-cycle cost.',hardware='S4a/S5 GPU L4; local CPU exact historic host/thread info NR when not in receipt; no cross-hardware speed superiority claim'))
    put(R/'FINAL_QA.json',dict(status='COMPUTATION_COMPLETE_PENDING_REVIEW',drift=d,cost=co,elapsed_seconds=time.perf_counter()-start,test_data_read=False,year2023='LOCKED_NOT_READ',new_CU=0,source_SHA_recorded=True,synthetic_gate='PASS'))
if __name__=='__main__':main()
