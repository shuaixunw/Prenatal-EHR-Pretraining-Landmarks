"""Frozen analysis paths: no file I/O, no model or outcome driven scope selection."""
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss

def population(c,l,d,endpoint,cut,family,variant,fids):
    field={'GDM':'gdm_main_24_28','SGA':'sga_china2021','LGA':'lga_china2021','sPTB37':'sptb_37','sPTB34':'sptb_34','HDP':'hdp_documented'}[endpoint]
    if family=='R03':field={'gdm_documented':'gdm_documented','gdm_24_28plus6':'gdm_sensitivity_24_28plus6','gdm_after24':'gdm_sensitivity_after24'}[variant]
    if family=='R05':field={'SGA':'sga_ig21','LGA':'lga_ig21'}[endpoint]
    y=l[field].fillna(False).astype(int).to_numpy()
    if family=='R04' and variant=='text_supported':y=(l.sptb_37_text_supported & (l.delivery_ga_day.lt(238) if endpoint=='sPTB34' else True)).fillna(False).astype(int).to_numpy()
    ongoing=l.delivery_ga_day.ge(cut).to_numpy();observed=l[field].notna().to_numpy();restrict=np.ones(len(c),bool)
    if endpoint=='GDM':
        ongoing&=~(l.gdm_documented.fillna(False)&l.gdm_documented_document_ga_day.lt(cut)).to_numpy()
        ongoing&=~l.ogtt_any_first_abnormal_available_ga_day.lt(cut).to_numpy()
        if family=='R03':restrict&=~l.suspected_overt_diabetes.fillna(False).to_numpy()
    if endpoint=='HDP':ongoing&=~(l.hdp_documented.fillna(False)&l.hdp_documented_document_ga_day.lt(cut)).to_numpy()
    if family=='R02':
        restrict&=c.anchor_level.isin([1,2]).to_numpy()
        if variant=='anchor12_strict_known':restrict&=np.isfinite(c.anchor_known_ga_days)&c.anchor_known_ga_days.lt(98)
        if variant=='anchor1_no_CRL':restrict&=(c.anchor_level.eq(1)&~c.crl_redated.fillna(False)).to_numpy()
    if family=='R04' and variant=='exclude_iatrogenic':restrict&=~l.iatrogenic_ptb.fillna(False).to_numpy()
    if family=='R05':restrict&=l.growth_ig21_ascertained.fillna(False).to_numpy()
    if family=='R11':
        core=[fids.index('L1_'+x) for x in ['hb','plt','alt','creatinine','hba1c','tsh']]
        good=d[d.feature_index.isin(core)&np.isfinite(d.value)&np.isfinite(d.measurement_ga_day)&np.isfinite(d.available_ga_day)&d.measurement_ga_day.lt(98)&d.available_ga_day.lt(98)]
        complete=good.groupby('pregnancy_seq').feature_index.nunique().eq(6)
        restrict&=c.pregnancy_seq.isin(complete[complete].index).to_numpy()
    return np.asarray(ongoing&observed&restrict,bool),y,np.asarray(ongoing&restrict,bool),observed

def strata(c,l,x,ep,variant,cut):
    if variant=='evidence_strata':
        if ep=='GDM':return l.gdm_confidence.fillna('unknown').astype(str).to_numpy()
        if ep.startswith('sPTB'):return l.sptb_confidence.fillna('unknown').astype(str).to_numpy()
        if ep=='HDP':return np.where(l.hdp_documented.fillna(False)&l.hdp_documented_document_ga_day.lt(cut),'prevalent','incident_or_negative')
        return np.where(l.growth_china2021_ascertained.fillna(False),'ascertained','unknown')
    field={'age':'age','parity':'parity','ART':'art','BMI':'prepreg_bmi'}[variant];v=x[field].to_numpy();out=np.full(len(x),'unknown',object);known=np.isfinite(v)
    if variant=='age':out[known]=np.where(v[known]<35,'below35','35plus')
    elif variant=='parity':out[known]=np.where(v[known]<1,'nulliparous','parous')
    elif variant=='ART':out[known]=np.where(v[known]==1,'ART','nonART')
    else:out[known]=np.asarray(['under18.5','18.5to24','24to28','28plus'])[np.digitize(v[known],[18.5,24,28])]
    return out

def propensity(x,observed,base,development,mothers):
    cols=['age','prepreg_bmi','parity','art','diabetes_family_history']+[f'd{f:02d}_count' for f in range(52)]
    train=base&development;target=observed.astype(int)
    if not train.any():return {'status':'NA_NO_DEVELOPMENT'},np.ones(len(x)),np.full(len(x),-1)
    if len(np.unique(target[train]))==1:return {'status':'CONSTANT_O_WEIGHTS_ONE_STRATA_NA'},np.ones(len(x)),np.full(len(x),-1)
    cat=['art','diabetes_family_history'];num=[name for name in cols if name not in cat]
    prep=ColumnTransformer([('numeric',make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler()),num),('categorical',make_pipeline(SimpleImputer(strategy='constant',fill_value=-999,keep_empty_features=True),OneHotEncoder(handle_unknown='ignore',sparse_output=False)),cat)],sparse_threshold=0)
    model=make_pipeline(prep,LogisticRegression(C=1,max_iter=5000))
    model.fit(x.loc[train,cols],target[train]);raw=model.predict_proba(x[cols])[:,1];p=np.clip(raw,.05,.95)
    prevalence=float(target[train].mean());w=prevalence/p;devobs=train&observed
    limits=np.quantile(w[devobs],[.01,.99]);w=np.clip(w,*limits)
    boundaries=np.unique(np.quantile(raw[train],[.2,.4,.6,.8]));groups=np.digitize(raw,boundaries)
    mw=pd.DataFrame({'mother':mothers[devobs],'w':w[devobs]}).groupby('mother').w.sum().to_numpy();ess=mw.sum()**2/(mw@mw)
    failed=(raw[train]<.01).mean()>.05 or ess<30 or ess<.2*len(mw)
    return {'status':'NA_POSITIVITY' if failed else 'PASS','clip':[.05,.95],'weight_limits':limits.tolist(),'ESS_mothers':float(ess),'quintile_boundaries':boundaries.tolist(),'development_only':True},w,groups

def diagnostics(y,p,pt,mothers,tie_seed=6204,weights=None):
    if not len(y):return {'status':'NA_EMPTY_EVALUATION'}
    if min(y.sum(),len(y)-y.sum())<5:return {'status':'NA_SMALL_CLASS_CELL','all_metrics_suppressed':True}
    w=np.ones(len(y)) if weights is None else np.asarray(weights);w=w/w.sum();both=len(np.unique(y))==2
    score={'status':'PASS','AUROC':float(roc_auc_score(y,p,sample_weight=w)) if both else None,'AUPRC':float(average_precision_score(y,p,sample_weight=w)) if both else None,'Brier':float(np.sum(w*(y-p)**2))}
    score.update(calibration_intercept=None,calibration_slope=None)
    if len(np.unique(mothers))>=100 and y.sum()>=20 and (1-y).sum()>=20:
        logit=np.log(np.clip(p,1e-7,1-1e-7)/np.clip(1-p,1e-7,1-1e-7));cal=LogisticRegression(penalty=None,max_iter=5000).fit(logit[:,None],y,sample_weight=w*len(y))
        score.update(calibration_intercept=float(cal.intercept_[0]),calibration_slope=float(cal.coef_[0,0]))
    threshold=float(np.sort(pt)[-max(1,int(np.ceil(len(pt)*.1)))]) if len(pt) else None
    score['tune_threshold']=threshold
    tie=np.random.default_rng(tie_seed).permutation(len(y));top=np.lexsort((tie,-p))[:int(np.ceil(len(y)*.1))]
    score['top10_case_coverage']=float(y[top].sum()/y.sum()) if y.sum() else None
    if threshold is not None:
        referred=p>=threshold;score['fixed_threshold_referral']=float(np.sum(w*referred));score['fixed_threshold_case_coverage']=float(np.sum(w*referred*y)/np.sum(w*y)) if np.sum(w*y) else None
    score['DCA']=[{'threshold':float(t),'net_benefit':float(np.sum(w*(p>=t)*y)-np.sum(w*(p>=t)*(1-y))*t/(1-t)),'treat_all':float(np.sum(w*y)-np.sum(w*(1-y))*t/(1-t)),'treat_none':0.} for t in np.arange(.01,.201,.01)]
    return score

def paired_auc(y,a,b,mother,universe):
    from paired_statistics import RankedAUC
    if not len(y):return {'status':'NA_EMPTY_EVALUATION'}
    mi=np.searchsorted(universe,mother);aa=RankedAUC(y,a,mi);bb=RankedAUC(y,b,mi);rng=np.random.default_rng(6203);n=len(universe);values=np.empty(2000)
    for k in range(2000):
        w=np.bincount(rng.integers(0,n,n),minlength=n);values[k]=aa(w)-bb(w)
    point=aa(np.ones(n))-bb(np.ones(n));valid=values[np.isfinite(values)]
    return {'status':'PASS' if np.isfinite(point) else 'NA_ONE_CLASS','difference':float(point) if np.isfinite(point) else None,'CI95':np.quantile(valid,[.025,.975]).tolist() if len(valid) else [None,None],'valid_replicates':len(valid),'invalid_replicates':2000-len(valid),'replicates':2000,'seed':6203}

def h3_ratio(numerator,denominator,denominator_CI):
    if denominator<=0 or denominator_CI[0] is None or denominator_CI[0]<=0<=denominator_CI[1]:return None
    return numerator/denominator
