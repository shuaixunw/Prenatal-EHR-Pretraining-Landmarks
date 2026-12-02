"""Whitelisted train_pack loader and development-only A3 pipeline validation."""
from pathlib import Path
import json,hashlib,time,zipfile,math
import numpy as np
import pandas as pd
import torch
from gpu_pipeline import GPUPregnancies,audit_batch,full_batches_by_bucket,BUCKETS
ROOT=Path('/content/s4a_run');OUT=ROOT/'outputs';DATA=ROOT/'data'
EXPECTED_ZIP='7c4aafb5701cb5834b7b73595bf718e2bb56078ffad9326d540f5ed1400ba843'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for z in iter(lambda:f.read(8*1024*1024),b''):h.update(z)
    return h.hexdigest()
def write_json(name,x):(OUT/name).write_text(json.dumps(x,indent=2,default=lambda v:v.item() if hasattr(v,'item') else str(v)))
def check_archive():
    p=DATA/'train_pack.zip';actual=sha(p)
    write_json('upload_receipt.json',{'verified_at_unix':time.time(),'sha256':actual,'expected':EXPECTED_ZIP,'matched':actual==EXPECTED_ZIP,'cloud_storage':'session ephemeral /content only','google_drive_used':False})
    if actual!=EXPECTED_ZIP:raise AssertionError('STOP_ARCHIVE_SHA256_MISMATCH')
    expected={'cohort_split.parquet','dynamic.parquet','feature_dictionary.json','manifest.json','model_input_contract.json','outcomes.parquet','standardization.json','static.parquet'}
    with zipfile.ZipFile(p) as z:
        assert set(z.namelist())=={'train_pack/'+n for n in expected},'Unexpected ZIP contents'
        for name in z.namelist():
            target=DATA/name;target.parent.mkdir(exist_ok=True)
            with target.open('wb') as f:f.write(z.read(name))
    pack=DATA/'train_pack';manifest=json.loads((pack/'manifest.json').read_text())
    for x in manifest['files']:assert sha(pack/x['file'])==x['sha256'],'STOP_PACK_FILE_HASH_MISMATCH'
    return pack

def load_pack(pack):
    cohort=pd.read_parquet(pack/'cohort_split.parquet')
    assert cohort.year.between(2019,2022).all() and cohort.pregnancy_seq.is_unique
    assert set(cohort.loc[cohort.year.le(2021),'mother_seq']).isdisjoint(set(cohort.loc[cohort.year.eq(2022),'mother_seq']))
    index=pd.Index(cohort.pregnancy_seq);n=len(cohort)
    dynamic=pd.read_parquet(pack/'dynamic.parquet')
    assert np.isfinite(dynamic.normalized_value).all()
    assert (dynamic.available_ga_day>=dynamic.measurement_ga_day).all()
    dynamic['row']=index.get_indexer(dynamic.pregnancy_seq)
    assert dynamic.row.ge(0).all()
    dynamic=dynamic.sort_values(['row','available_ga_day','feature_index'],kind='stable')
    counts=np.bincount(dynamic.row,minlength=n)
    starts=np.r_[0,np.cumsum(counts)]
    static=pd.read_parquet(pack/'static.parquet');rr=index.get_indexer(static.pregnancy_seq)
    assert (rr>=0).all() and not static.duplicated(['pregnancy_seq','feature_index']).any()
    v=np.zeros((n,27),np.float32);sa=np.zeros_like(v);known=np.zeros((n,27),bool)
    good=np.isfinite(static.normalized_value)&np.isfinite(static.available_ga_day)
    fi=static.feature_index.to_numpy(int)
    v[rr[good],fi[good]]=static.loc[good,'normalized_value'].to_numpy(np.float32)
    sa[rr[good],fi[good]]=static.loc[good,'available_ga_day'].to_numpy(np.float32)
    known[rr[good],fi[good]]=True
    def tensor(x,dtype=None):return torch.as_tensor(np.asarray(x),dtype=dtype,device='cuda')
    pop=GPUPregnancies(tensor(dynamic.feature_index.to_numpy(),torch.long),tensor(dynamic.normalized_value.to_numpy(),torch.float32),tensor(dynamic.measurement_ga_day.to_numpy(),torch.float32),tensor(dynamic.available_ga_day.to_numpy(),torch.float32),tensor(starts,torch.long),tensor(v),tensor(sa),tensor(known))
    train=torch.as_tensor(np.flatnonzero(cohort.year.le(2021)),device='cuda')
    val=torch.as_tensor(np.flatnonzero(cohort.year.eq(2022)),device='cuda')
    # Raw normalized arrays remain on GPU during training; CPU frames are needed
    # only for audit/baseline evaluation and are never forwarded to model heads.
    return pop,cohort,dynamic,train,val

def mother_order(cohort,ids,g):
    mothers=torch.as_tensor(cohort.mother_seq.to_numpy(),device='cuda',dtype=torch.long)
    unique=torch.unique(mothers[ids]);perm=torch.randperm(len(unique),device='cuda',generator=g)
    ranks=torch.empty_like(perm);ranks[perm]=torch.arange(len(perm),device='cuda')
    mi=torch.searchsorted(unique,mothers[ids])
    # Stable grouped mother shuffle, then frozen length bucketing keeps each
    # pregnancy once. It does not replace/oversample patients with rare outcomes.
    return ids[torch.argsort(ranks[mi],stable=True)]

def epoch_batches(pop,cohort,ids,seed):
    g=torch.Generator(device='cuda').manual_seed(seed)
    order=mother_order(cohort,ids,g)
    cuts=torch.randint(56,253,(len(ids),),device='cuda',generator=g).float()
    counts=[]
    for ix,cut in zip(order.split(1024),cuts.split(1024)):counts.append(pop.history_counts(ix,cut))
    counts=torch.cat(counts)
    batches=full_batches_by_bucket(order,cuts,counts,g)
    batches=[x for x in batches if len(x[0])==64]+[x for x in batches if len(x[0])<64]
    assert len(batches)==math.ceil(len(ids)/64)
    assert torch.cat([b[0] for b in batches]).unique().numel()==len(ids)
    return batches,g,counts

def validate_pipeline(pop,cohort,train):
    from objective_registry import audit_disabled_heads
    ga_checks=audit_disabled_heads()
    batches,g,counts=epoch_batches(pop,cohort,train,1101)
    qcounts=[];feature=torch.zeros(52,device='cuda',dtype=torch.long)
    for ids,cut,cap in batches:
        assert cohort.iloc[ids.cpu().numpy()].year.le(2021).all()
        b=pop.batch(ids,cut,cap,pop.uniforms(len(ids),g));audit_batch(b)
        for fid in [29,30,31]:assert b['qfid'][b['qvalid']].ne(fid).all().item()
        feature+=torch.bincount(b['qfid'][b['qvalid']],minlength=52)
        qcounts.append(b['qvalid'].sum(1).cpu().numpy())
    rawcounts=(pop.starts[train+1]-pop.starts[train]).cpu().numpy()
    target_counts=np.concatenate(qcounts);historical=counts.cpu().numpy()
    def summary(x):return {'n':len(x),'mean':float(np.mean(x)),'median':float(np.median(x)),'p90':float(np.quantile(x,.9)),'p99':float(np.quantile(x,.99))}
    result={'status':'PASS','scope_years':[2019,2020,2021],'clinical_data_in_model_inputs':True,'all_training_pregnancies_checked':len(train),'whole_sequence_lengths':summary(rawcounts),'random_prefix_history_lengths':summary(historical),'truncated_prefixes':int((historical>292).sum()),'truncated_fraction':float((historical>292).mean()),'query_targets_per_prefix':summary(target_counts),'query_count_distribution':{str(k):int((target_counts==k).sum()) for k in range(17)},'query_indicator_counts':feature.cpu().tolist(),'forbidden_ogtt_fids':[29,30,31],'history_available_strictly_before_cutoff':True,'future_measurement_strictly_after_cutoff':True,'terminal_ga_loss_zero_asserted_arms':['A1','A3','A4'],'optimizer_steps_for_complete_development_epoch':len(batches),'last_batch_examples':len(batches[-1][0]),'training_years_only':True,'validation_or_test_used_for_training':False}
    result['terminal_ga_disable_tests']=ga_checks
    result['batches_by_capacity']={str(c):sum(1 for b in batches if b[2]==c) for c in BUCKETS}
    result['complete_batches']=sum(len(b[0])==64 for b in batches)
    result['each_sample_exactly_once']=True
    write_json('pipeline_validation.json',result)
    return result
