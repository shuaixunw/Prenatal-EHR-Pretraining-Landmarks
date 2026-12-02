"""Frozen CLS+mean representations and preregistered L2 linear probes.

Local CPU-only fits; mmap cache, single process, exact predefined candidates.
Resumes completed jobs, waits for serial SHA-verified representation files.
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,time,warnings,hashlib
import numpy as np,pandas as pd,joblib
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
from sklearn.exceptions import ConvergenceWarning
from classical_s5 import calibration,put,sha,S

def main():
    for n in ['outputs/probe_jobs','local/probe_predictions','local/probe_models']:(S/n).mkdir(exist_ok=True,parents=True)
    c=pd.read_parquet(S/'local/cohort_partition.parquet');part=c.partition.to_numpy()
    mapping=json.loads((S/'config/authorization_v1.json').read_text())['landmark_endpoints']
    plan=json.loads((S/'config/checkpoint_plan.json').read_text());tasks=[]
    # Route-defining cells first, fixed before viewing any probe results.
    for frac in [.1,.01,.05,.25,1.]:
        for model in plan:
            for week,eps in mapping.items():
                for ep in eps:
                    for seed in ([4101] if frac==1 else [4101,4102,4103,4104,4105]):tasks.append((model,int(week),ep,frac,seed))
    pending=list(tasks);done=0
    while pending:
        advanced=False
        for position,(model,week,ep,frac,seed) in enumerate(pending):
            tag=f"{model['arm'].replace('+','plus')}_{model['seed']}_L{week}"
            key=f'{tag}_{ep}_f{frac:g}_s{seed}';out=S/'outputs/probe_jobs'/f'{key}.json'
            if out.exists():pending.pop(position);done+=1;advanced=True;break
            path=S/'local/representations'/f'{tag}.npy'
            if not path.exists():continue
            started=time.time();risk=np.load(S/f'local/risk_{ep}_L{week}.npz');y=risk['y'];ok=risk['risk']
            tr=np.load(S/f'local/subset_{ep}_L{week}_f{frac:g}_s{seed}.npy')
            tu=np.flatnonzero(ok&(part=='val_tune'));ca=np.flatnonzero(ok&(part=='val_cal'))
            row={'key':key,'model':model['arm']+'-Frozen-LR','arm':model['arm'],'pretraining_seed':model['seed'],'draw_seed':seed,'endpoint':ep,'landmark':week,'fraction':frac,'representation':'CLS concatenated with mean of known history tokens, query decoder excluded','train_n':len(tr),'train_events':int(y[tr].sum()),'val_tune_n':len(tu),'val_cal_n':len(ca),'val_cal_events':int(y[ca].sum()),'checkpoint_path':model.get('Drive_path'),'checkpoint_sha256':model.get('sha256'),'initialization_only':model['arm']=='A0','script_sha256':sha(Path(__file__)),'subset_sha256':sha(S/f'local/subset_{ep}_L{week}_f{frac:g}_s{seed}.npy'),'fit_years':[2019,2020,2021],'selection_year':2022,'evaluation_partition':'val_cal','diagnostic_validation_only':True}
            if y[tr].sum()<10 or len(np.unique(y[tr]))<2 or len(np.unique(y[tu]))<2 or len(np.unique(y[ca]))<2:
                row['status']='SKIPPED_INSUFFICIENT_EVENTS_OR_CLASSES';put(out,row)
            else:
                x=np.load(path,mmap_mode='r');assert x.shape==(len(c),1024)
                scale=StandardScaler();xt=scale.fit_transform(x[tr].astype(np.float64));xu=scale.transform(x[tu].astype(np.float64));xc=scale.transform(x[ca].astype(np.float64))
                best_score=-np.inf;best=None;best_C=None;attempts=[]
                for cv in [.001,.01,.1,1,10,100]:
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter('always',ConvergenceWarning)
                        fit=LogisticRegression(C=cv,penalty='l2',solver='lbfgs',max_iter=5000,random_state=seed).fit(xt,y[tr])
                    score=float(roc_auc_score(y[tu],fit.predict_proba(xu)[:,1]))
                    attempts.append({'C':cv,'val_tune_AUROC':score,'converged':not any(issubclass(w.category,ConvergenceWarning) for w in caught),'iterations':int(fit.n_iter_.max())})
                    if score>best_score:best_score=score;best=fit;best_C=cv
                p=best.predict_proba(xc)[:,1];pu=best.predict_proba(xu)[:,1]
                rank=np.lexsort((c.pregnancy_seq.to_numpy()[ca],-p));top=rank[:int(np.ceil(len(ca)*.1))]
                row.update(status='COMPLETE',AUROC=float(roc_auc_score(y[ca],p)),AUPRC=float(average_precision_score(y[ca],p)),Brier=float(brier_score_loss(y[ca],p)),selected_C=best_C,val_tune_AUROC=best_score,attempts=attempts,elapsed_seconds=time.time()-started,top10_case_coverage=float(y[ca][top].sum()/y[ca].sum()),val_tune_top10_threshold=float(np.sort(pu)[-int(np.ceil(len(pu)*.1))]),**calibration(y[ca],p))
                row['decision_net_benefit']={str(round(t,2)):float(np.mean((p>=t)*y[ca])-np.mean((p>=t)*(1-y[ca]))*t/(1-t)) for t in np.arange(.01,.201,.01)}
                np.savez_compressed(S/'local/probe_predictions'/f'{key}.npz',val_cal_rows=ca,prediction=p,val_tune_rows=tu,val_tune_prediction=pu)
                joblib.dump({'scale':scale,'classifier':best},S/'local/probe_models'/f'{key}.joblib',compress=3)
                put(out,row);del x,xt,xu,xc
            pending.pop(position);done+=1;advanced=True
            put(S/'outputs/probe_progress.json',{'completed_jobs':done,'total_jobs':len(tasks),'last':key,'remaining_jobs':len(pending),'evaluation_year':2022})
            print('FROZEN_PROBE_DONE',done,len(tasks),key,flush=True);break
        if not advanced:
            if (S/'local/STOP_PROBES').exists():return
            time.sleep(15)
    put(S/'outputs/probes_complete.json',{'complete':True,'unique_fit_jobs':len(tasks),'full_labels_draws_fit_once_per_pretraining_seed':True})

if __name__=='__main__':main()
