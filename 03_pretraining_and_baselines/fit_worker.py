"""Single-thread registered development refits, tune-only thresholds; no val_cal score."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from local_common import *
import numpy as np,pandas as pd,joblib,gzip,gc,traceback
from prepare_development import group_draw
from analysis_core import population
from fit_library import fit_classifier,preprocessor_parameters,clean
class IntegrityError(RuntimeError):pass
TRUST={};FEATURES={};RISKS={}
def check(path,digest):
    if path not in TRUST:
        if sha(path)!=digest:raise IntegrityError('FROZEN_SOURCE_SHA_MISMATCH')
        TRUST[path]=digest
    elif TRUST[path]!=digest:raise IntegrityError('INCONSISTENT_SOURCE_SHA')
def small(n):return '<5' if n<5 else int(n)
def token(task):return hashlib.sha256(task['task_id'].encode()).hexdigest()[:32]
def feature(variant,week):
    key=(variant,week)
    if key not in FEATURES:
        # Bound residency to one raw matrix; all arrays stay readonly mmap-backed.
        FEATURES.clear();p=R/f'private/features/{variant}_L{week}.npy';a=np.load(p,mmap_mode='r');assert a.dtype==np.float64 and a.shape[1]==807
        manifest=read(R/'reports/FULL_FEATURES_COMPLETE.json');proof=manifest['main_views'][str(week)] if variant=='main' else next(x for x in manifest['views'] if x['variant']==variant and x['landmark']==week)
        check(p,proof['sha256']);FEATURES[key]=a
    return FEATURES[key]
def risk(task,c,labels,fids):
    v=task['variant'];family=task['family'];week=task['landmark'];ep=task['endpoint'];key=(family,v,week,ep)
    if key not in RISKS:
        l=labels
        if family=='R09':l=pd.read_parquet(R/f'private/{v}_labels.parquet')
        # Only R11 needs dynamic completeness, frozen once under the exact six-lab rule.
        effective_family='MAIN' if family=='R11' else family
        ok,y,_,_=population(c,l,None,ep,week*7,effective_family,v,fids)
        if family=='R11':ok&=np.load(R/'private/SIX_CORE_COMPLETE.npy')
        p=R/f'private/risks/{hashlib.sha256(str(key).encode()).hexdigest()[:24]}.npz';p.parent.mkdir(exist_ok=True)
        if p.exists():
            with np.load(p) as z:np.testing.assert_array_equal(z['risk'],ok);np.testing.assert_array_equal(z['y'],y)
        else:np.savez_compressed(p,risk=ok,y=y)
        RISKS[key]=(ok,y,p)
    return RISKS[key]
def representation(task,variant):
    if variant=='main':
        p=S5/f'local/representations/A3_{task["pretraining_seed"]}_L{task["landmark"]}.npy'
        model=next(x for x in read(R/'config/MODELS.json') if x['arm']=='A3' and x['seed']==task['pretraining_seed'])
        entry=next(x for x in read(S5/'outputs/encoding_manifest.json')['completed'] if x['arm']=='A3' and x['seed']==task['pretraining_seed'] and x['landmark']==task['landmark'])
        if entry['checkpoint_sha256']!=model['sha256']:raise IntegrityError('MAIN_REPRESENTATION_ENCODER_SHA_MISMATCH')
        check(p,entry['sha256'])
        return p,model['sha256']
    key=f'{variant}_A3_{task["pretraining_seed"]}_L{task["landmark"]}';p=R/f'private/accepted_outputs/{key}_representation.npy'
    progress=R/'reports/ENCODING_PROGRESS.json'
    if not p.exists() or not progress.exists():return None,None
    records=read(progress)['records'];found=next((x for x in records if x['job']['key']==key),None)
    if found is None:return None,None
    f=found['accepted_files'][0];check(p,f['sha256']);return p,found['job']['model']['sha256']
def work(task,c,base_labels,fids,columns,main_lookup):
    cpu_guard();identifier=token(task);receipt=R/f'private/fits/receipts/{identifier}.json'
    if receipt.exists():
        row=read(receipt)
        for x in row.get('artifacts',[]):check(R/x['path'],x['sha256'])
        return row
    family=task['family'];v=task['variant'] if family in ['R01','R08','R09'] else 'main';h3=family=='H3'
    rp=None;checkpoint=None
    if task['model']=='A3' and not h3:
        rp,checkpoint=representation(task,v)
        if rp is None:return None
    ok,y,riskfile=risk(task,c,base_labels,fids);part=c.partition.to_numpy();mother=c.mother_seq.to_numpy();dev=np.flatnonzero(ok&(part=='development'))
    if family in ['R01','R08']:
        subset=S5/f'local/subset_{task["endpoint"]}_L{task["landmark"]}_f{task["fraction"]:g}_s{task["draw_seed"]}.npy';tr=np.load(subset)
        assert np.isin(tr,dev).all()
    else:tr=dev[group_draw(mother[dev],y[dev],task['fraction'],task['draw_seed'])]
    tu=np.flatnonzero(ok&(part=='val_tune'));assert (c.year.to_numpy()[tr]<=2021).all() and (c.year.to_numpy()[tu]==2022).all()
    folder=R/'private/fits';(folder/'subsets').mkdir(parents=True,exist_ok=True);(folder/'models').mkdir(exist_ok=True);(folder/'parameters').mkdir(exist_ok=True);(folder/'tune_predictions').mkdir(exist_ok=True);(folder/'receipts').mkdir(exist_ok=True)
    subset=folder/f'subsets/{identifier}.npy'
    if subset.exists():np.testing.assert_array_equal(np.load(subset),tr)
    else:np.save(subset,tr)
    row={'task_id':task['task_id'],'family':family,'variant':task['variant'],'endpoint':task['endpoint'],'landmark':task['landmark'],'model':task['model'],'fraction':task['fraction'],'draw_seed':task['draw_seed'],'pretraining_seed':task['pretraining_seed'],'train_n':small(len(tr)),'train_events':small(int(y[tr].sum())),'tune_n':small(len(tu)),'subset_sha256':sha(subset),'risk_sha256':sha(riskfile),'status':'PENDING','test_unlocked':False,'val_cal_scored':False,'artifacts':[]}
    if y[tr].sum()<10 or len(np.unique(y[tr]))<2 or not len(tu) or (h3 and len(np.unique(y[tu]))<2):
        row.update(status='PRESPECIFIED_NA',reason='TRAINING_EVENT_CLASS_OR_H3_TUNE_SELECTION_RULE');put(receipt,row);return row
    assert not (folder/f'models/{identifier}.joblib').exists(),'UNACCEPTED_MODEL_LEFTOVER_REQUIRES_REVIEW'
    source_task=main_lookup[f'main__Summary-LR_{task["endpoint"]}_L14_f{task["fraction"]:g}_s{task["draw_seed"]}'] if h3 else task
    src=ROOT/source_task['source_model']['path'];check(src,source_task['source_model']['sha256']);original=joblib.load(src)
    if rp is not None:
        a=np.load(rp,mmap_mode='r');assert a.shape==(len(c),1024);xt=np.asarray(a[tr],dtype=np.float64);xu=np.asarray(a[tu],dtype=np.float64);assert np.isfinite(xt).all() and np.isfinite(xu).all()
    else:
        a=feature(v,task['landmark']);cols=list(original['columns']);col_ids=[columns.index(name) for name in cols]
        xt=pd.DataFrame(np.array(a[np.ix_(tr,col_ids)],copy=True),columns=cols);xu=pd.DataFrame(np.array(a[np.ix_(tu,col_ids)],copy=True),columns=cols)
        if h3:
            med= C/f'pretest_assets_step9_v1/private/H3_A3_{task["pretraining_seed"]}_L14_future_medians.npy'
            manifest=read(C/'pretest_assets_step9_v1/reports/H3_FEATURE_ASSET_MANIFEST.json');entry=next(x for x in manifest['models'] if x['seed']==task['pretraining_seed']);check(med,entry['median_sha256']);m=np.load(med,mmap_mode='r')
            for i in range(6):xt[f'future_median_{i}']=m[tr,i];xu[f'future_median_{i}']=m[tu,i]
            checkpoint=entry['checkpoint_sha256']
    tick=time.time();put(R/'reports/ACTIVE_FIT.json',{'task_id':task['task_id'],'status':'RUNNING','started_unix':tick})
    bundle,pt,chosen=fit_classifier(task,original,xt,xu,y[tr],y[tu]);cpu_guard()
    model=folder/f'models/{identifier}.joblib';temp=model.with_suffix('.partial');joblib.dump(bundle,temp,compress=3);temp.replace(model)
    tp=folder/f'tune_predictions/{identifier}.npz';np.savez_compressed(tp,global_rows=tu,raw_prediction=pt)
    parameters={'task_id':task['task_id'],'source_model_sha256':source_task['source_model']['sha256'],'subset_sha256':row['subset_sha256'],'risk_sha256':row['risk_sha256'],'columns':bundle['columns'],'preprocessing':preprocessor_parameters(bundle['preprocessor']),'classifier_class':type(bundle['classifier']).__name__,'positive_class':1,'chosen':chosen,'checkpoint_sha256':checkpoint,'raw_probability':True,'model_sha256':sha(model)}
    pp=folder/f'parameters/{identifier}.json.gz'
    with pp.open('wb') as raw:
        with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as f:f.write(json.dumps(clean(parameters),sort_keys=True,separators=(',',':'),allow_nan=False).encode())
    row.update(status='COMPLETE',elapsed_seconds=time.time()-tick,chosen=chosen,checkpoint_sha256=checkpoint,artifacts=[{'path':p.relative_to(R).as_posix(),'sha256':sha(p)} for p in [model,pp,tp,subset]])
    put(receipt,row);del a,xt,xu,bundle,original;gc.collect();return row
def main():
    assert read(R/'reports/FULL_FEATURES_COMPLETE.json')['status']=='PASS'
    jobs=read(R/'config/DEVELOPMENT_FIT_JOBS.json')['jobs'];c=pd.read_parquet(R/'private/cohort.parquet');assert c.year.between(2019,2022).all();labels=pd.read_parquet(R/'private/main_labels.parquet');columns=read(R/'config/FEATURE_COLUMNS.json');fids=[x['feature_id'] for x in read(PACK/'feature_dictionary.json')['dynamic']['features']]
    registry=read(C/'s7s8_reduced_rehearsal_v1/config/FINAL_ANALYSIS_REGISTRY_UNCHANGED.json');rows=registry.get('rows',registry.get('tasks'));lookup={x['baseline_task_id']:x for x in rows if x['family']=='MAIN'}
    pending=list(jobs);done=[];idle_since=None
    while pending:
        advanced=False
        for i,task in enumerate(pending):
            row=work(task,c,labels,fids,columns,lookup)
            if row is None:continue
            pending.pop(i);done.append(row);advanced=True;idle_since=None
            put(R/'reports/FIT_PROGRESS.json',{'completed':len(done),'planned':len(jobs),'remaining':len(pending),'completed_models':sum(x['status']=='COMPLETE' for x in done),'prespecified_NA':sum(x['status']=='PRESPECIFIED_NA' for x in done),'test_unlocked':False})
            if len(done)%20==0:storage_guard();print('S6A_FIXED_CLASSIFIERS_ACCEPTED',len(done),len(jobs),flush=True)
            break
        if not advanced:
            cpu_guard();idle_since=idle_since or time.time();put(R/'reports/FIT_WAITING.json',{'status':'WAITING_APPROVED_CLOUD_REPRESENTATIONS','remaining':len(pending),'test_unlocked':False})
            stopped=(R/'reports/CLOUD_STOP_REPORT.json').exists() or ((R/'reports/CLOUD_PHASE_STATUS.json').exists() and read(R/'reports/CLOUD_PHASE_STATUS.json')['status']=='STOPPED')
            if stopped:put(R/'reports/LOCAL_FIT_INTERIM.json',{'status':'READY_CPU_FITS_COMPLETE_CLOUD_DEPENDENCY_STOPPED','accepted':len(done),'remaining':len(pending),'do_not_call_complete':True});return
            time.sleep(5)
    put(R/'reports/ALL_FIXED_CLASSIFIERS_COMPLETE.json',{'status':'PASS','jobs':len(done),'records':done,'val_cal_scored':False,'test_unlocked':False,'no_parameter_search_except_original_H3_grid':True});print('S6A_ALL_REGISTERED_CLASSIFIERS_COMPLETE',flush=True)
if __name__=='__main__':
    try:main()
    except BaseException as e:
        put(R/'private/FIT_WORKER_ERROR.json',{'type':type(e).__name__,'traceback':traceback.format_exc()});put(R/'reports/FIT_STOP_REPORT.json',{'status':'STOPPED','type':type(e).__name__,'test_unlocked':False})
        if isinstance(e,IntegrityError):(R/'private/GLOBAL_STOP').write_text(type(e).__name__)
        (R/'private/STOP_CPU').write_text(type(e).__name__);print('S6A_CPU_FIT_STOPPED',type(e).__name__,flush=True);sys.exit(1)
