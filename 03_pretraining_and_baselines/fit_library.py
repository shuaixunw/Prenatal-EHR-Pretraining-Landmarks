"""Original fixed-model preprocessing and fit math; no val_cal prediction."""
import numpy as np
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer

def fit_classifier(task,original,xtrain,xtune,ytrain,ytune):
    h3=task['family']=='H3';is_xgb=task['model']=='Summary-XGBoost';is_probe=task['model']=='A3' and not h3
    prep=None if is_xgb else clone(original['scale'] if is_probe else original['preprocessor'])
    if h3:
        transformers=[]
        for name,transformer,cols in prep.transformers:transformers.append((name,transformer,list(cols)+[f'future_median_{i}' for i in range(6)] if name=='numeric' else cols))
        prep.set_params(transformers=transformers)
    if is_xgb:
        xx=xtrain[original['columns']].to_numpy(np.float32);xt=xtune[original['columns']].to_numpy(np.float32)
    elif is_probe:
        xx=prep.fit_transform(xtrain);xt=prep.transform(xtune);assert np.isfinite(xx).all() and np.isfinite(xt).all()
    else:
        cols=list(original['columns'])+([f'future_median_{i}' for i in range(6)] if h3 else [])
        xx=prep.fit_transform(xtrain[cols]);xt=prep.transform(xtune[cols]);assert np.isfinite(xx).all() and np.isfinite(xt).all()
    best=None;best_auc=-np.inf;chosen=None;attempts=[]
    for C in ([.001,.01,.1,1,10,100] if h3 else [task['fixed_C']]):
        fit=clone(original['classifier'])
        if is_xgb:
            fit.set_params(n_estimators=task['fixed_n_estimators'],early_stopping_rounds=None,callbacks=None,n_jobs=1)
            for name,value in task['fixed_XGB'].items():assert fit.get_params()[name]==value
            fit.fit(xx,ytrain,verbose=False)
        else:
            if not h3:assert fit.C==C
            fit.set_params(C=C);fit.fit(xx,ytrain)
        pt=fit.predict_proba(xt)[:,1];assert np.isfinite(pt).all() and (pt>=0).all() and (pt<=1).all()
        auc=float(roc_auc_score(ytune,pt)) if h3 else 0.
        attempts.append({'C':C,'val_tune_AUROC_for_selection':auc if h3 else None})
        if auc>best_auc:best=fit;best_auc=auc;chosen=C;best_pred=pt
    columns=None if is_probe else list(original['columns'])+([f'future_median_{i}' for i in range(6)] if h3 else [])
    bundle={'preprocessor':prep,'classifier':best,'columns':columns,'raw_probabilities':True,'model_kind':'H3_augmented_Summary_LR' if h3 else task['model']}
    if is_probe:bundle['scale']=prep
    threshold=float(np.sort(best_pred)[-max(1,int(np.ceil(.1*len(best_pred))))])
    return bundle,best_pred,{'selected_C':chosen,'selected_XGB':task.get('fixed_XGB'),'fixed_n_estimators':task.get('fixed_n_estimators'),'val_tune_top10_threshold':threshold,'H3_attempts':attempts if h3 else None,'preprocessing_fit_on_development_only':True,'val_cal_used_for_selection':False,'probability_transform':'none_raw_primary'}

def clean(x):
    if isinstance(x,np.ndarray):return {'dtype':str(x.dtype),'shape':list(x.shape),'values':clean(x.tolist())}
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,float) and not np.isfinite(x):return {'nonfinite':'NaN' if np.isnan(x) else '+Inf' if x>0 else '-Inf'}
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    return x
def preprocessor_parameters(obj):
    if obj is None:return {'kind':'native_missing_no_preprocessing'}
    if isinstance(obj,ColumnTransformer):return {'kind':'ColumnTransformer','output_sparse':bool(obj.sparse_output_),'output_feature_names':obj.get_feature_names_out().tolist(),'components':[{'name':n,'columns':clean(cols),'transform':preprocessor_parameters(t)} for n,t,cols in obj.transformers_ if not isinstance(t,str)]}
    if isinstance(obj,Pipeline):return {'kind':'Pipeline','steps':[{'name':n,'parameters':preprocessor_parameters(t)} for n,t in obj.steps]}
    if isinstance(obj,StandardScaler):return clean({'kind':'StandardScaler','mean':obj.mean_,'scale':obj.scale_,'var':obj.var_,'n_samples_seen':obj.n_samples_seen_,'with_mean':obj.with_mean,'with_std':obj.with_std})
    if isinstance(obj,SimpleImputer):return clean({'kind':'SimpleImputer','strategy':obj.strategy,'fill_value':obj.fill_value,'statistics':obj.statistics_,'keep_empty_features':obj.keep_empty_features,'add_indicator':obj.add_indicator,'missing_indicator_features':obj.indicator_.features_ if obj.indicator_ is not None else []})
    if isinstance(obj,OneHotEncoder):return clean({'kind':'OneHotEncoder','categories':obj.categories_,'handle_unknown':obj.handle_unknown,'drop':obj.drop,'drop_idx':obj.drop_idx_,'sparse_output':obj.sparse_output})
    raise RuntimeError('UNKNOWN_PREPROCESSING_TYPE_'+type(obj).__name__)
