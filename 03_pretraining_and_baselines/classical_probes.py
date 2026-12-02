"""L14 classical baselines, same frozen labels and 2022 tune/cal split as S3."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
from common import *
import warnings,time
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
from sklearn.exceptions import ConvergenceWarning
from frozen_labels import derive,HASHES

def features(c,d):
    names=json.loads((PACK/'feature_dictionary.json').read_text())['static']
    st=pd.read_parquet(PACK/'static.parquet');st=st[st.available_ga_day.lt(98)]
    x=st.pivot(index='pregnancy_seq',columns='feature_index',values='value').reindex(index=c.pregnancy_seq,columns=range(27));x.columns=names
    x=x.reset_index(drop=True).astype(float)
    h=d[d.measurement_ga_day.lt(98)&d.available_ga_day.lt(98)].sort_values(['pregnancy_seq','available_ga_day','feature_index'],kind='stable').copy()
    # First/last follows knowledge chronology; measurement days retained separately.
    rows=[];cols=[]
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
        z.columns=[f'd{fid:02d}_{s}' for s in z.columns];cols+=list(z.columns);rows.append(z.reset_index(drop=True))
    full=pd.concat([x]+rows,axis=1).replace([np.inf,-np.inf],np.nan)
    cats=[n for n in names if n in ['advanced_maternal_age','menstrual_regularity','dysmenorrhea','art','is_multipara','has_prior_preterm','has_prior_abortion','cesarean_history','prior_surgery_history','chronic_hypertension','heart_disease','kidney_disease','hepatitis','smoking','hypertension_family_history','diabetes_family_history']]
    return full,names,cats

def main():
    started=time.time();c=cohort();d=pd.read_parquet(PACK/'dynamic.parquet')
    labels=derive(PACK,d).set_index('pregnancy_seq').reindex(c.pregnancy_seq).reset_index()
    x,static,cats=features(c,d);del d
    vm=np.unique(c.loc[c.year.eq(2022),'mother_seq']);np.random.default_rng(5202).shuffle(vm);tm=set(vm[:len(vm)//2]);tune=c.year.eq(2022)&c.mother_seq.isin(tm);cal=c.year.eq(2022)&~c.mother_seq.isin(tm)
    train=c.year.le(2021);risk=['age','prepreg_bmi','parity','art','diabetes_family_history']
    models={'Summary-LR':list(x.columns),'Static-LR':static,'Clinical-Risk-LR':risk}
    write('classical_feature_specification.json',{'landmark_day':98,'history_predicates':'measurement_ga_day<98 and available_ga_day<98; static available_ga_day<98','first_last_order':'available_ga_day, stable source order; latest available history; measurement days separately retained','std':'sample ddof1 only >=2 measurements','OLS':'on measured day, requires at least two distinct measured days','categorical_features':cats,'features_by_model':models,'imputation':'continuous development-eligible median with missing indicator; all-missing zero; categorical separate -999 missing category; no validation-fitted transform','C_grid':[.001,.01,.1,1,10,100]})
    output=[]
    for ep,col in [('GDM','gdm_main_24_28'),('SGA','sga_china2021'),('LGA','lga_china2021')]:
        eligible=labels.delivery_ga_day.ge(98)&labels[col].notna()
        if ep=='GDM':eligible&=~(labels.gdm_documented&labels.gdm_documented_document_ga_day.lt(98));eligible&=~labels.ogtt_any_first_abnormal_available_ga_day.lt(98)
        tr=(eligible&train).to_numpy();tu=(eligible&tune).to_numpy();ca=(eligible&cal).to_numpy();y=labels[col].fillna(False).astype(int).to_numpy()
        for tag,columns in models.items():
            cat=[z for z in columns if z in cats];num=[z for z in columns if z not in cats]
            prep=ColumnTransformer([('numeric',make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler()),num),('categorical',make_pipeline(SimpleImputer(strategy='constant',fill_value=-999,keep_empty_features=True),OneHotEncoder(handle_unknown='ignore',sparse_output=False)),cat)],sparse_threshold=0)
            xx=prep.fit_transform(x.loc[tr,columns]);xt=prep.transform(x.loc[tu,columns]);xc=prep.transform(x.loc[ca,columns]);scores=[];fits=[];attempts=[]
            for cv in [.001,.01,.1,1,10,100]:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always',ConvergenceWarning)
                    lr=LogisticRegression(C=cv,solver='lbfgs',penalty='l2',max_iter=5000,random_state=1101).fit(xx,y[tr])
                scores.append(roc_auc_score(y[tu],lr.predict_proba(xt)[:,1]));fits.append(lr)
                attempts.append({'C':cv,'iterations':int(lr.n_iter_.max()),'converged':not any(issubclass(w.category,ConvergenceWarning) for w in caught)})
            best=int(np.argmax(scores));pred=fits[best].predict_proba(xc)[:,1]
            row={'endpoint':ep,'model':tag,'train_n':int(tr.sum()),'val_tune_n':int(tu.sum()),'val_cal_n':int(ca.sum()),'val_cal_events':int(y[ca].sum()),'selected_C':[.001,.01,.1,1,10,100][best],'AUROC':roc_auc_score(y[ca],pred),'AUPRC':average_precision_score(y[ca],pred),'Brier':brier_score_loss(y[ca],pred),'val_tune_AUROCs':scores,'optimizer_attempts':attempts,'input_columns':len(columns),'encoded_columns':xx.shape[1],'diagnostic_only':True,'split_seed':5202}
            output.append(row);write('classical_probes.json',{'scope_year':2022,'label_code_sha256':HASHES,'results':output,'elapsed_seconds':time.time()-started})
            print('CLASSICAL_PROBE_DONE',ep,tag,row['AUROC'],flush=True)
    existing=json.loads((OLD/'outputs/representation_probes.json').read_text())['results']
    for row in output:
        ref=next(v for v in existing if v['endpoint']==row['endpoint'])
        assert all(row[k]==ref[k] for k in ['train_n','val_tune_n','val_cal_n','val_cal_events'])
    write('classical_split_checks.json',{'passed':True,'same_risk_sets_and_mother_tune_cal_as_S3':True,'neural_networks_trained':0,'evaluation_years':[2022]})
if __name__=='__main__':main()
