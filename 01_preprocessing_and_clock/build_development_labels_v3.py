from s1_common import *
from label_rules_s1_v3 import derive,VERSION
from pathlib import Path
c=pd.read_parquet(LOCAL/'development_mapping.parquet');assert c.year.le(2022).all()
BASE=LOCAL;ev=BASE/'raw_evidence'
LOCAL=S1/'local/labels_v3';OUT=S1/'outputs/labels_v3'
LOCAL.mkdir(exist_ok=False);OUT.mkdir(exist_ok=False)
import s1_common as io;io.OUT=OUT
dx=pd.read_parquet(ev/'development_diagnoses.parquet');surg=pd.read_parquet(ev/'development_surgery.parquet');nb=pd.read_parquet(ev/'development_delivery.parquet')
dx['source_type']='raw_integrated'
extra=pd.read_parquet(ev/'development_dedicated_discharge.parquet');extra['source_type']='raw_discharge_diagnosis'
ad=pd.read_parquet(ev/'development_admission_diagnoses.parquet');ad['source_type']='admission_current_diagnoses'
pr=pd.read_parquet(ev/'development_prenatal.parquet');pr['source_type']='prenatal_current_diagnoses'
dx=pd.concat([dx,extra,ad,pr],ignore_index=True)
assert dx.year.le(2022).all() and surg.year.le(2022).all() and nb.year.le(2022).all()
dynamic=pd.read_parquet(S1/'local/build_v2/dynamic_clean.parquet')
features=json.loads((S1/'outputs/build_v2/dynamic_feature_dictionary.json').read_text('utf-8'))['features']
labels=derive(c,dx,surg,dynamic,[a['feature_id'] for a in features])
counts=[];conflicts=[]
for field,col in [('birth_weight_g','新生儿（一）体重'),('infant_sex','新生儿（一）性别'),('apgar_1min','新生儿（一）apgar评分1分钟'),('apgar_5min','新生儿（一）apgar评分5分钟')]:
    v=nb[col].astype('string').str.strip().map({'1':'M','2':'F','男':'M','女':'F'}) if field=='infant_sex' else pd.to_numeric(nb[col],errors='coerce')
    if field=='birth_weight_g':v=v.where(v.gt(0))
    if field.startswith('apgar'):v=v.where(v.between(0,10))
    z=pd.DataFrame({'pregnancy_id':nb.pregnancy_id,'value':v}).dropna();conflict=z.groupby('pregnancy_id').value.nunique().gt(1);bad=set(conflict[conflict].index)
    unique=z[~z.pregnancy_id.isin(bad)].drop_duplicates('pregnancy_id').set_index('pregnancy_id').value
    labels[field]=labels.pregnancy_id.map(unique)
    conflicts.append(dict(field=field,ambiguous_pregnancies_n=len(bad),retained_pregnancies_n=int(labels[field].notna().sum())))
    labels[field+'_source_conflict']=labels.pregnancy_id.isin(bad)
    legacy=path('v026/inputs/L5_outcomes_and_pathology.parquet')
    old=ds.dataset(legacy).to_table(filter=ds.field('pregnancy_id').isin(c.pregnancy_id.tolist()),columns=['pregnancy_id',field]).to_pandas().set_index('pregnancy_id')[field]
    o=labels.pregnancy_id.map(old);valid=o.notna()&labels[field].notna()
    diff=(o.ne(labels[field]) if field=='infant_sex' else (pd.to_numeric(o)-pd.to_numeric(labels[field])).abs().gt(1e-6))&valid
    counts.append(dict(field=field,both_available_n=int(valid.sum()),different_n=int(diff.sum()),reason='pregnancy+delivery-date linkage versus historical mother-only first record; some sex values previously U; unresolved raw conflicts withheld'))
labels['sga_lga_status']='NOT_DERIVED_AWAIT_S2_EXTERNAL_STANDARD'
parquet(LOCAL/'outcomes_development.parquet',labels)
table('newborn_relinking.csv',counts);table('newborn_conflicts.csv',conflicts)
tab=[]
for lab in [False,True]:
    for doc in [False,True]:
        mask=labels.gdm_lab_ascertained&labels.gdm_lab_candidate.eq(lab)&labels.gdm_documented.eq(doc)
        tab.append(dict(lab_positive=lab,document_positive=doc,pregnancies_n=int(mask.sum()),overt_diabetes_n=int((mask&labels.suspected_overt_diabetes).sum())))
table('gdm_lab_document_crosstab.csv',tab)
rows=[]
for year,sub in [('all_2019_2022',labels)]+[(str(y),labels[labels.year.eq(y)]) for y in range(2019,2023)]:
    for field in ['sptb_37','sptb_34','sptb_28','iatrogenic_ptb','pprom_candidate','gdm_documented','gdm_lab_candidate','ogtt_complete_any','ogtt_complete_after24','suspected_overt_diabetes','hdp_documented','pe_documented']:
        rows.append(dict(year=year,outcome=field,denominator_n=len(sub),events_n=int(sub[field].sum()),events_pct=100*sub[field].mean()))
table('development_outcomes.csv',rows)
cons=[]
for outcome,evidence in [('sptb_37','spontaneous_text'),('sptb_37','induction_text')]:
    for pos in [False,True]:
        sub=labels[labels[outcome].eq(pos)];cons.append(dict(outcome=outcome,outcome_positive=pos,evidence=evidence,denominator_n=len(sub),evidence_n=int(sub[evidence].sum())))
orders=pd.concat([pd.read_parquet(ev/'development_orders_inpatient.parquet'),pd.read_parquet(ev/'development_orders_outpatient.parquet')],ignore_index=True)
treated=set(orders.loc[orders['医嘱名称'].fillna('').str.contains(r'拉贝洛尔|硝苯地平|甲基多巴|乌拉地尔|硝普钠|酚妥拉明'),'pregnancy_id'])
for pos in [False,True]:
    sub=labels[labels.hdp_documented.eq(pos)];cons.append(dict(outcome='hdp_documented',outcome_positive=pos,evidence='antihypertensive_order_not_administration',denominator_n=len(sub),evidence_n=int(sub.pregnancy_id.isin(treated).sum())))
table('label_consistency.csv',cons)
js(OUT/'label_rule_status.json',{'code_sha256':sha(Path(__file__).with_name('label_rules_s1_v3.py')),'version':VERSION,'test_labels_derived':False,'clinical_status':'S1 candidate definitions, must be approved/frozen in S2; any future change requires identical dev rederivation before S6','OGTT_protocol':'explicit three timed analytes same measurement day; 75g load not independently established','PPROM':'candidate only, prelabor sequence unverified','onset':'documentation time is not biological onset; no invented onset','SGA_LGA':'not derived; await S2 reference'})
finish('labels_v3',{'label_rule_version':VERSION,'test_labels_derived':False})
log('Development/validation candidate labels and newborn linkage complete. No test labels generated.')
