"""Frozen-grid classical models. Fits development only, selects val_tune only.

Per-fit probabilities and fitted estimators stay in local/. Aggregate metrics
go to outputs/. Model loops resume only already completed exact-key jobs.
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys,json,time,hashlib,warnings,itertools,concurrent.futures
import numpy as np,pandas as pd,joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
from sklearn.exceptions import ConvergenceWarning
S=Path(__file__).resolve().parents[1];N=S.parents[1]
_CACHE={}
CAT=['advanced_maternal_age','menstrual_regularity','dysmenorrhea','art','is_multipara','has_prior_preterm','has_prior_abortion','cesarean_history','prior_surgery_history','chronic_hypertension','heart_disease','kidney_disease','hepatitis','smoking','hypertension_family_history','diabetes_family_history']

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,d):
    q=p.with_suffix('.tmp');q.write_text(json.dumps(d,ensure_ascii=False,indent=2,default=lambda x:x.item() if hasattr(x,'item') else str(x)),encoding='utf-8');q.replace(p)
def calibration(y,p):
    z=np.log(np.clip(p,1e-7,1-1e-7)/np.clip(1-p,1e-7,1-1e-7))[:,None]
    lr=LogisticRegression(penalty=None,solver='lbfgs',max_iter=5000).fit(z,y)
    return {'calibration_intercept':float(lr.intercept_[0]),'calibration_slope':float(lr.coef_[0,0])}

def job(spec):
    ep,week,frac,seed,model=spec
    key=f'{model}_{ep}_L{week}_f{frac:g}_s{seed}'
    out=S/'outputs/classical_jobs'/f'{key}.json'
    if out.exists():return {'key':key,'cached':True}
    start=time.time()
    if _CACHE.get('week')!=week:
        _CACHE.clear();_CACHE['week']=week
        _CACHE['x']=pd.read_parquet(S/f'local/features_L{week}.parquet')
        _CACHE['cohort']=pd.read_parquet(S/'local/cohort_partition.parquet')
    x=_CACHE['x'];c=_CACHE['cohort'];risk=np.load(S/f'local/risk_{ep}_L{week}.npz')
    y=risk['y'];ok=risk['risk'];part=c.partition.to_numpy()
    tr=np.load(S/f'local/subset_{ep}_L{week}_f{frac:g}_s{seed}.npy')
    tu=np.flatnonzero(ok&(part=='val_tune'));ca=np.flatnonzero(ok&(part=='val_cal'))
    row={'key':key,'model':model,'endpoint':ep,'landmark':week,'fraction':frac,'draw_seed':seed,'pretraining_seed':None,'fit_years':[2019,2020,2021],'selection_year':2022,'selection_partition':'val_tune','evaluation_partition':'val_cal','train_n':len(tr),'train_events':int(y[tr].sum()),'val_tune_n':len(tu),'val_cal_n':len(ca),'val_cal_events':int(y[ca].sum()),'diagnostic_validation_only':True,'script_sha256':sha(Path(__file__)),'train_pack_sha256':'7c4aafb5701cb5834b7b73595bf718e2bb56078ffad9326d540f5ed1400ba843','protocol_sha256':'ec4f6e51b7f89665c81f1c16af12dc0ec5d85cf90abfc78f47c790a4512b06dc','subset_sha256':sha(S/f'local/subset_{ep}_L{week}_f{frac:g}_s{seed}.npy')}
    if y[tr].sum()<10 or len(np.unique(y[tr]))<2 or len(np.unique(y[tu]))<2 or len(np.unique(y[ca]))<2:
        row['status']='SKIPPED_INSUFFICIENT_EVENTS_OR_CLASSES';put(out,row);return row
    static=json.loads((N/'stages/S1/packs/train_pack/feature_dictionary.json').read_text())['static']
    cols=list(x.columns) if model in ['Summary-LR','Summary-XGBoost'] else static
    if model.startswith('Clinical-Risk'):cols=['age','prepreg_bmi','parity','art','diabetes_family_history']
    if model=='Clinical-Risk-Glycemia-LR':
        # This control requires the last MEASURED value, not knowledge-ordered
        # last. Those two derived columns are prepared separately below.
        add=pd.read_parquet(S/'local/glycemia_L14.parquet')
        x=pd.concat([x,add],axis=1);cols=cols+list(add.columns)
    cat=[v for v in cols if v in CAT];num=[v for v in cols if v not in cat]
    prep=ColumnTransformer([('numeric',make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler()),num),('categorical',make_pipeline(SimpleImputer(strategy='constant',fill_value=-999,keep_empty_features=True),OneHotEncoder(handle_unknown='ignore',sparse_output=False)),cat)],sparse_threshold=0)
    if model=='Summary-XGBoost':
        # Keep original units and native missing values, same summary windows.
        xx=x.iloc[tr][cols].to_numpy(np.float32);xt=x.iloc[tu][cols].to_numpy(np.float32);xc=x.iloc[ca][cols].to_numpy(np.float32)
        prep=None
    else:
        xx=prep.fit_transform(x.loc[tr,cols]);xt=prep.transform(x.loc[tu,cols]);xc=prep.transform(x.loc[ca,cols])
    best_score=-np.inf;best=None;best_cfg=None;attempts=[]
    grid=[{'C':v} for v in [.001,.01,.1,1,10,100]]
    if model=='Summary-XGBoost':grid=[dict(max_depth=d,min_child_weight=w,reg_lambda=r) for d,w,r in itertools.product([2,3],[1,5],[1,10])]
    for cfg in grid:
        if model=='Summary-XGBoost':
            from xgboost import XGBClassifier
            fit=XGBClassifier(**cfg,n_estimators=1000,early_stopping_rounds=50,learning_rate=.05,subsample=.8,colsample_bytree=.8,n_jobs=1,random_state=seed,tree_method='hist',eval_metric='auc')
            fit.fit(xx,y[tr],eval_set=[(xt,y[tu])],verbose=False);converged=True
        else:
            fit=LogisticRegression(**cfg,penalty='l2',solver='lbfgs',max_iter=5000,random_state=seed)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always',ConvergenceWarning);fit.fit(xx,y[tr])
            converged=not any(issubclass(w.category,ConvergenceWarning) for w in caught)
        score=float(roc_auc_score(y[tu],fit.predict_proba(xt)[:,1]));attempts.append({'params':cfg,'val_tune_AUROC':score,'converged':converged,'iterations':int(fit.n_iter_.max()) if hasattr(fit,'n_iter_') else int(fit.best_iteration)+1})
        if score>best_score:best_score=score;best=fit;best_cfg=cfg
    p=best.predict_proba(xc)[:,1];pt=best.predict_proba(xt)[:,1]
    row.update(status='COMPLETE',AUROC=float(roc_auc_score(y[ca],p)),AUPRC=float(average_precision_score(y[ca],p)),Brier=float(brier_score_loss(y[ca],p)),selected_params=best_cfg,val_tune_AUROC=best_score,attempts=attempts,elapsed_seconds=time.time()-start,**calibration(y[ca],p))
    # Ranking ties are deterministic using the frozen anonymous sequence order.
    rank=np.lexsort((c.pregnancy_seq.to_numpy()[ca],-p));top=rank[:int(np.ceil(len(ca)*.1))]
    row['top10_case_coverage']=float(y[ca][top].sum()/y[ca].sum())
    row['val_tune_top10_threshold']=float(np.sort(pt)[-int(np.ceil(len(pt)*.1))])
    net={str(round(t,2)):float(np.mean((p>=t)*y[ca])-np.mean((p>=t)*(1-y[ca]))*t/(1-t)) for t in np.arange(.01,.201,.01)}
    row['decision_net_benefit']=net
    np.savez_compressed(S/'local/classical_predictions'/f'{key}.npz',val_cal_rows=ca,prediction=p,val_tune_rows=tu,val_tune_prediction=pt)
    joblib.dump({'preprocessor':prep,'classifier':best,'columns':cols},S/'local/classical_models'/f'{key}.joblib',compress=3)
    put(out,row);return {'key':key,'elapsed_seconds':row['elapsed_seconds'],'status':'COMPLETE'}

def main():
    for name in ['outputs/classical_jobs','local/classical_predictions','local/classical_models']:(S/name).mkdir(exist_ok=True,parents=True)
    auth=json.loads((S/'config/authorization_v1.json').read_text());tasks=[]
    for w,eps in auth['landmark_endpoints'].items():
        for frac in [.10,.01,.05,.25,1.]:
            for ep in eps:
                for seed in ([4101] if frac==1 else [4101,4102,4103,4104,4105]):
                    for model in ['Summary-LR','Static-LR','Summary-XGBoost']:
                        tasks.append((ep,int(w),frac,seed,model))
                    if w=='14':
                        for model in ['Clinical-Risk-LR','Clinical-Risk-Glycemia-LR']:tasks.append((ep,14,frac,seed,model))
    # Feed bounded work, so first L14/10% fits yield a timing estimate early.
    # Local host has 16 GB shared with desktop applications. A failed four-
    # worker attempt exhausted committed memory; sequential fits preserve all
    # numerical settings, candidates and completed-job artifacts.
    with concurrent.futures.ProcessPoolExecutor(max_workers=1) as pool:
        pending={};it=iter(tasks);done=0
        for _ in range(2):
            try:spec=next(it);pending[pool.submit(job,spec)]=spec
            except StopIteration:break
        while pending:
            ready,_=concurrent.futures.wait(pending,return_when=concurrent.futures.FIRST_COMPLETED)
            for f in ready:
                spec=pending.pop(f)
                try:r=f.result()
                except Exception:
                    import traceback
                    (S/'local/classical_failure.txt').write_text(traceback.format_exc());raise
                done+=1;put(S/'outputs/classical_progress.json',{'completed_jobs':done,'total_jobs':len(tasks),'last':r,'evaluation_year':2022})
                print('CLASSICAL_DONE',done,len(tasks),r['key'],flush=True)
                try:n=next(it);pending[pool.submit(job,n)]=n
                except StopIteration:pass
    put(S/'outputs/classical_complete.json',{'complete':True,'unique_fit_jobs':len(tasks),'full_fraction_draws_fit_once':True})

if __name__=='__main__':main()
