"""Development-only ascertainment propensity and frozen IPW/quintile parameters."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from local_common import *
import numpy as np,pandas as pd,joblib,gzip,gc
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.linear_model import LogisticRegression
from analysis_core import population
from fit_library import preprocessor_parameters,clean
def main():
    c=pd.read_parquet(R/'private/cohort.parquet');l=pd.read_parquet(R/'private/main_labels.parquet');part=c.partition.to_numpy();mother=c.mother_seq.to_numpy();fids=[x['feature_id'] for x in read(PACK/'feature_dictionary.json')['dynamic']['features']];columns=read(R/'config/FEATURE_COLUMNS.json')
    registry=read(C/'s7s8_reduced_rehearsal_v1/config/FINAL_ANALYSIS_REGISTRY_UNCHANGED.json');rows=registry.get('rows',registry.get('tasks'));cells=sorted({(x['endpoint'],x['landmark']) for x in rows if x['family']=='R07'})
    cols=['age','prepreg_bmi','parity','art','diabetes_family_history']+[f'd{f:02d}_count' for f in range(52)];ci=[columns.index(x) for x in cols];artifacts=[];folder=R/'private/propensity';folder.mkdir(exist_ok=True)
    for ep,week in cells:
        cpu_guard();key=f'{ep}_L{week}';path=folder/(key+'.json');assert not path.exists(),'Do not overwrite accepted propensity cell'
        _,_,base,O=population(c,l,None,ep,week*7,'R07','IPW',fids);dev=base&(part=='development');train=np.flatnonzero(dev);active=np.flatnonzero(base&(part!='val_cal'));a=np.load(R/f'private/features/main_L{week}.npy',mmap_mode='r');x=pd.DataFrame(np.array(a[np.ix_(active,ci)],copy=True),columns=cols);loc=pd.Index(active).get_indexer(train);assert (loc>=0).all()
        y=O.astype(int);report={'cell':key,'columns':cols,'source':'original known-before-landmark raw summaries','probability_clip':[.05,.95],'dev_fit_only':True,'C':1,'class_weight':None,'test_unlocked':False,'artifacts':[]}
        if not len(train) or len(np.unique(y[train]))==1:
            report.update(status='CONSTANT_O_WEIGHTS_ONE_STRATA_NA',constant_probability=float(y[train][0]) if len(train) else None,weight_policy='all ones; no propensity strata',development_observations='nonempty' if len(train) else 'empty')
        else:
            cat=['art','diabetes_family_history'];num=[z for z in cols if z not in cat]
            prep=ColumnTransformer([('numeric',make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler()),num),('categorical',make_pipeline(SimpleImputer(strategy='constant',fill_value=-999,keep_empty_features=True),OneHotEncoder(handle_unknown='ignore',sparse_output=False)),cat)],sparse_threshold=0)
            model=make_pipeline(prep,LogisticRegression(C=1,max_iter=5000));model.fit(x.iloc[loc],y[train]);p=model.predict_proba(x)[:,1];assert np.isfinite(p).all()
            prevalence=float(y[train].mean());w=prevalence/np.clip(p,.05,.95);devobs_local=loc[O[train]];limits=np.quantile(w[devobs_local],[.01,.99]);w=np.clip(w,*limits);boundaries=np.unique(np.quantile(p[loc],[.2,.4,.6,.8]))
            mw=pd.DataFrame({'mother':mother[train[O[train]]],'weight':w[devobs_local]}).groupby('mother').weight.sum().to_numpy();ess=float(mw.sum()**2/(mw@mw));failed=(p[loc]<.01).mean()>.05 or ess<30 or ess<.2*len(mw)
            mp=folder/(key+'.joblib');joblib.dump(model,mp,compress=3);pp=folder/(key+'_parameters.json.gz')
            numerical={'preprocessing':preprocessor_parameters(model[0]),'prevalence':prevalence,'weight_limits':limits.tolist(),'quintile_boundaries':boundaries.tolist(),'C':1,'numeric_and_categorical_preprocessing_original':True}
            with pp.open('wb') as raw:
                with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as f:f.write(json.dumps(clean(numerical),sort_keys=True,separators=(',',':'),allow_nan=False).encode())
            pred=folder/(key+'_dev_tune_prediction.npz');np.savez_compressed(pred,global_rows=active,raw_propensity=p,stabilized_clipped_weight=w,quintile=np.digitize(p,boundaries))
            report.update(status='NA_POSITIVITY' if failed else 'COMPLETE',weight_limits=limits.tolist(),quintile_boundaries=boundaries.tolist(),dev_weighted_ESS_mothers=ess,observed_prevalence_development=prevalence,artifacts=[{'path':p.relative_to(R).as_posix(),'sha256':sha(p)} for p in [mp,pp,pred]])
        put(path,report);artifacts.append({'cell':key,'status':report['status'],'receipt':path.relative_to(R).as_posix(),'sha256':sha(path)});del a,x;gc.collect()
    put(R/'reports/PROPENSITY_PARAMETERS_COMPLETE.json',{'status':'PASS','cells':artifacts,'no_val_cal_predictions':True,'test_unlocked':False,'constant_or_positivity_NA_preserved':True});print('S6A_PROPENSITY_PARAMETERS_FROZEN',len(artifacts),flush=True)
if __name__=='__main__':main()
