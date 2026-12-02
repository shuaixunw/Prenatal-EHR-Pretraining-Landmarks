"""Authorized independent one-way sealing. NEVER derives test outcome labels.

Run only after development cleaning/normalization and label source code are fixed.
Output visibility is limited to file rows, field names and SHA256. No test clinical
descriptives/metrics or model selection. Once manifest is written, no data reopening.
"""
from s1_common import *
from cleaning_rules_v2 import clean_candidates,daily_merge,RULE_VERSION
from static_unit_rules import measure as anthropometry
import importlib.util
EV=LOCAL/'raw_evidence';PACK=S1/'local/sealed_test_pack';PACK.mkdir(exist_ok=True)
assert not any(PACK.iterdir()),'Refusing to reopen or overwrite a nonempty sealed pack.'
defs=json.loads((S1/'outputs/build_v2/dynamic_feature_dictionary.json').read_text('utf-8'))['features']
fmap={x['feature_id']:x['feature_index'] for x in defs}
sf=json.loads((OUT/'static_feature_dictionary.json').read_text('utf-8'))['features']
dynsc=json.loads((S1/'local/build_v2/dynamic_standardization.json').read_text('utf-8'))
stsc=json.loads((LOCAL/'static_standardization_v2.json').read_text('utf-8'))
fixed_hashes={name:sha(Path(__file__).with_name(name)) for name in ['cleaning_rules.py','cleaning_rules_v2.py','static_unit_rules.py','label_rules_s1_v3.py','text_rules_s1.py']}
assert all(a['fit_years']==[2019,2020,2021] for a in dynsc+stsc)
clock=pd.read_parquet(EV/'test_clock_2023.parquet')
late=pd.read_parquet(EV/'later_metadata_2024.parquet')
raw24=pd.read_parquet(LOCAL/'later_feature_staging/raw_dynamic_2024.parquet')
def candidate(d,column,edd=False):
    d=d.copy();d['_anchor']=pd.to_datetime(d[column],format='mixed',errors='coerce').dt.normalize()
    if edd:d['_anchor']=d['_anchor']-pd.Timedelta(days=280)
    ga=(d._record_day-d._anchor).dt.days
    return d[ga.between(0,315)].sort_values('_record_day').drop_duplicates('pregnancy_id').set_index('pregnancy_id')
def late_clock():
    c=late.copy()
    ad=pd.read_parquet(EV/'later2024_admissions.parquet');pr=pd.read_parquet(EV/'later2024_prenatal.parquet')
    for name,d,col,edd in [('prenatal_lmp',pr,'末次月经',False),('admission_lmp',ad,'末次月经',False),('admission_edd',ad,'预产期',True)]:
        q=candidate(d,col,edd);c[name]=c.pregnancy_id.map(q._anchor);c[name+'_known_at']=c.pregnancy_id.map(q._record_day)
    d=raw24[raw24.feature_id.eq('L1_crl')&raw24.standard_value.gt(0)&raw24.standard_unit.eq('mm')&raw24.count_in_default_view&~raw24.available_after_delivery&raw24.available_time.notna()].copy()
    d['scan_day']=d.event_time.dt.normalize()
    g=d.groupby(['pregnancy_id','scan_day'],as_index=False).agg(crl_mm=('standard_value','median'),crl_known_at=('available_time','max'))
    g['crl_ga_day']=np.floor(8.052*np.sqrt(g.crl_mm)+23.73+.5)
    g['crl_anchor']=g.scan_day-pd.to_timedelta(g.crl_ga_day,unit='D')
    av=(g.crl_known_at.dt.normalize()-g.crl_anchor).dt.days
    g=g[g.crl_ga_day.lt(98)&av.between(0,97)].sort_values(['scan_day','crl_known_at']).drop_duplicates('pregnancy_id').set_index('pregnancy_id')
    for col in ['scan_day','crl_ga_day','crl_anchor','crl_known_at']:c[col]=c.pregnancy_id.map(g[col])
    early=(c.prenatal_lmp_known_at-c.prenatal_lmp).dt.days.between(0,97);has=c.crl_anchor.notna()
    diff=(c.scan_day-c.prenatal_lmp).dt.days-c.crl_ga_day;redate=early&has&diff.abs().gt(np.where(c.crl_ga_day.lt(63).fillna(False),5,7))
    c['anchor_level']=0;c['anchor_date']=pd.NaT;c['anchor_known_at']=pd.NaT;c['crl_redated']=redate;c['redating_days']=0.
    c.loc[early,'anchor_level']=1;c.loc[early,'anchor_date']=c.loc[early,'prenatal_lmp'];c.loc[early,'anchor_known_at']=c.loc[early,'prenatal_lmp_known_at']
    c.loc[redate,'anchor_date']=c.loc[redate,'crl_anchor'];c.loc[redate,'redating_days']=(c.loc[redate,'crl_anchor']-c.loc[redate,'prenatal_lmp']).dt.days
    c.loc[early&has,'anchor_known_at']=c.loc[early&has,['prenatal_lmp_known_at','crl_known_at']].max(axis=1)
    q=~early&has;c.loc[q,'anchor_level']=2;c.loc[q,'anchor_date']=c.loc[q,'crl_anchor'];c.loc[q,'anchor_known_at']=c.loc[q,'crl_known_at']
    for name in ['admission_lmp','admission_edd']:
        q=c.anchor_level.eq(0)&c[name].notna();c.loc[q,'anchor_level']=3;c.loc[q,'anchor_date']=c.loc[q,name];c.loc[q,'anchor_known_at']=c.loc[q,name+'_known_at']
    c['s8_early_anchor_eligible']=c.anchor_level.isin([1,2]);c['maternal_fetal_concordance_eligible']=c.anchor_level.eq(1)&~c.crl_redated;c['anchor_known_ga_days']=(c.anchor_known_at-c.anchor_date).dt.days
    return c
late=late_clock()
allc=pd.concat([clock,late],ignore_index=True)
ref=pq.read_table(path('v026/inputs/clinical_rebuild/outputs/_work/cohort.parquet'),columns=['pregnancy_id','patient_id']).to_pandas().set_index('pregnancy_id').patient_id
old=allc.pregnancy_id.map(ref)
allc['identity_conflict']=old.notna()&old.astype(str).ne(allc.patient_id.astype(str))
allc['main_clock_eligible']=allc.anchor_level.gt(0)&~allc.identity_conflict
rng=np.random.default_rng(20261023);allc['pregnancy_seq']=rng.permutation(np.arange(20000000,20000000+len(allc)))
parquet(LOCAL/'sealed_serial_mapping.parquet',allc)
# The writer knows counts/schemas before writing. Final inspection is hashes only.
inventory=[]
def emit(name,d):
    assert 'pregnancy_id' not in d and 'patient_id' not in d
    assert not any(pd.api.types.is_datetime64_any_dtype(d[col]) for col in d)
    p=PACK/name;parquet(p,d)
    inventory.append(dict(file=name,rows_n=len(d),fields=list(d.columns),sha256=sha(p)))
meta=allc[['pregnancy_seq','year','anchor_level','crl_redated','redating_days','s8_early_anchor_eligible','maternal_fetal_concordance_eligible','anchor_known_ga_days','identity_conflict','main_clock_eligible']].copy()
mother_ids=allc.patient_id.unique();mother_serials=np.random.default_rng(20261024).permutation(len(mother_ids))+50000000
mothermap=dict(zip(mother_ids,mother_serials))
meta['mother_seq']=allc.patient_id.map(mothermap)
parquet(LOCAL/'sealed_mother_serial_mapping.parquet',pd.DataFrame({'patient_id':mother_ids,'mother_seq':mother_serials}))
emit('cohort_metadata.parquet',meta.sort_values('pregnancy_seq'))
delivery_reference=allc[['pregnancy_seq']].copy()
delivery_reference['delivery_ga_day']=(allc.delivery_date-allc.anchor_date).dt.days
# GA is a numeric raw outcome ingredient / coordinate conversion, not sPTB,
# GDM, SGA or any other derived endpoint label. Do not summarize test GA.
emit('raw_delivery_reference.parquet',delivery_reference)
use=allc[allc.main_clock_eligible]
columns=['pregnancy_id','feature_id','standard_value','numeric_value','parse_status','unit_status','raw_value','raw_unit','event_time','available_time','count_in_default_view','outside_reference_range','time_basis']
q=ds.dataset(path('processed_data/cohorts/dynamic52_84927_long.parquet')).to_table(filter=ds.field('pregnancy_id').isin(use.loc[use.year.eq(2023),'pregnancy_id'].tolist()),columns=columns).to_pandas()
q=pd.concat([q,raw24[columns]],ignore_index=True)
q=q.merge(use[['pregnancy_id','pregnancy_seq','anchor_date','delivery_date']],on='pregnancy_id',validate='many_to_one')
q['feature_index']=q.feature_id.map(fmap).astype('int16')
q=clean_candidates(q);q=q[q.exclusion_reason.eq('retained')]
merged=daily_merge(q)
means={x['feature_index']:x['mean'] for x in dynsc};sd={x['feature_index']:x['sd'] for x in dynsc}
merged['normalized_value']=((merged.value-merged.feature_index.map(means))/merged.feature_index.map(sd).replace(0,1)).astype('float32')
emit('dynamic_all_antenatal.parquet',merged)
first=merged.groupby('pregnancy_seq').available_ga_day.min()
# Static 2023 uses the archive; the only magnitude-based height cases are
# withheld exactly as on development data, using existing provenance status.
vals=ds.dataset(path('processed_data/cohorts/static27_84927.parquet')).to_table(filter=ds.field('pregnancy_id').isin(clock.pregnancy_id.tolist())).to_pandas().set_index('pregnancy_id')
provs=[]
for name in ['static24_84927_provenance.parquet','static27_84927_anthropometry_provenance.parquet']:
    p=path('processed_data/cohorts/'+name);provs.append(ds.dataset(p).to_table(filter=ds.field('pregnancy_id').isin(clock.pregnancy_id.tolist()),columns=['pregnancy_id','feature','observed_at','parse_status'] if 'anthropometry' in name else ['pregnancy_id','feature','observed_at']).to_pandas())
prv=pd.concat(provs,ignore_index=True);bad=set(prv.loc[prv.parse_status.eq('bare_magnitude_m_to_cm'),'pregnancy_id'])
for f in ['height_cm','prepreg_bmi']:vals.loc[vals.index.isin(bad),f]=np.nan
first_document=prv.groupby('pregnancy_id').observed_at.min()
first_clock=(pd.to_datetime(clock.pregnancy_id.map(first_document)).reset_index(drop=True)-clock.anchor_date.reset_index(drop=True)).dt.days
first_lmp=(clock.prenatal_lmp_known_at-clock.anchor_date).dt.days.reset_index(drop=True)
first_dynamic=clock.pregnancy_id.map(allc.set_index('pregnancy_id').pregnancy_seq).map(first).reset_index(drop=True)
first_static_by_id=pd.Series(pd.concat([first_clock,first_lmp,first_dynamic],axis=1).min(axis=1).to_numpy(),index=clock.pregnancy_id)
strows=[]
for i,f in enumerate(sf):
    p=prv[prv.feature.eq(f)].sort_values('observed_at').drop_duplicates('pregnancy_id').set_index('pregnancy_id')
    sub=clock[['pregnancy_id','anchor_date']].copy();sub['pregnancy_seq']=sub.pregnancy_id.map(allc.set_index('pregnancy_id').pregnancy_seq)
    obs=pd.to_datetime(sub.pregnancy_id.map(p.observed_at));strict=(obs-sub.anchor_date).dt.days
    available=strict if f in ['height_cm','prepreg_weight_kg','prepreg_bmi'] else sub.pregnancy_id.map(first_static_by_id)
    strows.append(pd.DataFrame({'pregnancy_seq':sub.pregnancy_seq,'feature_index':i,'value':sub.pregnancy_id.map(vals[f]),'available_ga_day':available,'strict_available_ga_day':strict}))
# Re-extract 2024 stable facts from the same source fields and fixed functions.
spec=importlib.util.spec_from_file_location('static_parser',path('processed_data/build_static24.py'));sm=importlib.util.module_from_spec(spec);spec.loader.exec_module(sm)
ad=pd.read_parquet(EV/'later2024_admissions.parquet').sort_values('_record_day');pr=pd.read_parquet(EV/'later2024_prenatal.parquet').sort_values('_record_day')
num=sm.NUMERIC;binary=sm.BINARY
for _,row in allc[allc.year.eq(2024)].iterrows():
    history=ad[ad.pregnancy_id.eq(row.pregnancy_id)];book=pr[pr.pregnancy_id.eq(row.pregnancy_id)];values={};observed={}
    for f,col in {**num,**binary}.items():
        parsefn=sm.numeric if f in num else sm.binary
        z=[(parsefn(rec[col],f),rec['_record_day']) for _,rec in history.iterrows() if col in rec]
        z=[x for x in z if pd.notna(x[0])]
        values[f]=z[0][0] if z else np.nan;observed[f]=z[0][1] if z else pd.NaT
    for f,base in sm.DERIVED.items():
        values[f]=float(values[base]>=35) if f=='advanced_maternal_age' and pd.notna(values[base]) else (float(values[base]>0) if pd.notna(values[base]) else np.nan);observed[f]=observed[base]
    for f,col,unit,lower,upper in [('height_cm','初诊检查：身高','cm',100,250),('prepreg_weight_kg','初诊检查：孕前体重','kg',20,300)]:
        candidates=[]
        for _,rec in book.iterrows():
            v=anthropometry(rec[col],'height' if unit=='cm' else 'weight')
            if pd.notna(v):candidates.append((v,rec['_record_day']))
        values[f]=candidates[0][0] if candidates else np.nan;observed[f]=candidates[0][1] if candidates else pd.NaT
    values['prepreg_bmi']=values['prepreg_weight_kg']/(values['height_cm']/100)**2 if pd.notna(values['height_cm']) and pd.notna(values['prepreg_weight_kg']) else np.nan
    observed['prepreg_bmi']=max(observed['height_cm'],observed['prepreg_weight_kg']) if pd.notna(values['prepreg_bmi']) else pd.NaT
    known=[(t-row.anchor_date).days for t in observed.values() if pd.notna(t) and pd.notna(row.anchor_date)]
    if pd.notna(first.get(row.pregnancy_seq,np.nan)):known.append(first.get(row.pregnancy_seq))
    if pd.notna(row.get('prenatal_lmp_known_at')) and pd.notna(row.anchor_date):known.append((row.prenatal_lmp_known_at-row.anchor_date).days)
    first_visit=min(known) if known else np.nan
    for i,f in enumerate(sf):
        ga=(observed[f]-row.anchor_date).days if pd.notna(observed[f]) and pd.notna(row.anchor_date) else np.nan
        strows.append(pd.DataFrame([dict(pregnancy_seq=row.pregnancy_seq,feature_index=i,value=values[f],available_ga_day=ga if f in ['height_cm','prepreg_weight_kg','prepreg_bmi'] else first_visit,strict_available_ga_day=ga)]))
st=pd.concat(strows,ignore_index=True);mu={x['feature_index']:x['mean'] for x in stsc};sig={x['feature_index']:x['sd'] for x in stsc}
st['normalized_value']=((st.value-st.feature_index.map(mu))/st.feature_index.map(sig).replace(0,1)).astype('float32')
emit('static.parquet',st.sort_values(['pregnancy_seq','feature_index']))
# Raw clinical fields, no derived endpoint flags. Calendar dates become relative
# days; direct IDs/names are never copied into the final pack. Structured raw
# diagnosis strings remain local, required to run the identical frozen label code.
mapseq=allc.set_index('pregnancy_id').pregnancy_seq;mapanchor=allc.set_index('pregnancy_id').anchor_date
source_sets=[('delivery',['分娩孕周（周）','分娩孕周（天）','新生儿（一）性别','新生儿（一）体重','新生儿（一）apgar评分1分钟','新生儿（一）apgar评分5分钟','分娩方式','胎数']),('diagnoses',None),('dedicated_discharge',None),('admission_diagnoses',None),('prenatal',['初步诊断'])]
for name,wanted in source_sets:
    frames=[]
    for prefix in ['test2023','later2024']:
        a=pd.read_parquet(EV/(prefix+'_'+name+'.parquet'));a=a[a.pregnancy_id.isin(mapseq.index)]
        z=pd.DataFrame({'pregnancy_seq':a.pregnancy_id.map(mapseq)})
        if wanted is None:wanted_cols=[k for k in a if k=='出院诊断名称' or re.fullmatch(r'出院诊断\d+|诊断\d+',k) or 'icde' in k.lower() or k=='初步诊断']
        else:wanted_cols=[k for k in wanted if k in a]
        for col in wanted_cols:
            z[col]=a[col].astype('string').str.replace(r'\b(?:19|20)\d{2}[-/]\d{1,2}[-/]\d{1,2}\b','[DATE_REDACTED]',regex=True)
        for col in ['_record_day','入院时间','出院时间','病案首页病历时间','分娩结局病历时间','病历时间','破膜日期时间']:
            if col in a:z[col+'_ga_day']=(pd.to_datetime(a[col],format='mixed',errors='coerce').dt.normalize()-a.pregnancy_id.map(mapanchor)).dt.days
        frames.append(z)
    emit('raw_'+name+'.parquet',pd.concat(frames,ignore_index=True))
# Preserve all source OGTT results, including unparseable/unit-unknown results,
# as raw outcome ingredients; no complete-OGTT/GDM flags computed for test years.
ogtt=['L1_ogtt_0h','L1_ogtt_1h','L1_ogtt_2h'];cols=['pregnancy_id','feature_id','raw_value','raw_unit','event_time','available_time']
a=ds.dataset(ROOT/'processed_data/cohorts/dynamic52_84927_long.parquet').to_table(filter=ds.field('pregnancy_id').isin(clock.pregnancy_id.tolist())&ds.field('feature_id').isin(ogtt),columns=cols).to_pandas();a=pd.concat([a,raw24.loc[raw24.feature_id.isin(ogtt),cols]],ignore_index=True)
z=a[['feature_id','raw_value','raw_unit']].copy();z['pregnancy_seq']=a.pregnancy_id.map(mapseq);z['measurement_ga_day']=(pd.to_datetime(a.event_time).dt.normalize()-a.pregnancy_id.map(mapanchor)).dt.days;z['available_ga_day']=(pd.to_datetime(a.available_time).dt.normalize()-a.pregnancy_id.map(mapanchor)).dt.days
emit('raw_ogtt.parquet',z)
js(PACK/'manifest.json',{'generated_at':now(),'years':[2023,2024],'files':inventory,'cleaning_code_sha256':fixed_hashes,'label_code_used_on_development_sha256':fixed_hashes['label_rules_s1_v3.py'],'derived_labels_generated':False,'normalization_fitted':False,'normalization_source':'development2019-2021 parameters, immutable','normalization_sha256':sha(LOCAL/'static_standardization_v2.json')+';'+sha(S1/'local/build_v2/dynamic_standardization.json'),'lock':'LOCAL_ONLY_DO_NOT_READ_OR_UPLOAD_BEFORE_S6','raw_diagnoses':'structured diagnostic strings retained as outcome ingredients, not predictor inputs; direct IDs/dates omitted','all_antenatal_weeks_retained':True})
manifest_sha=sha(PACK/'manifest.json')
js(LOG/'sealed_test_pack_inventory.json',{'generated_at':now(),'manifest_sha256':manifest_sha,'files':inventory,'note':'only rows/fields/hash; no outcome statistics; no derived labels'})
with (ROOT/'v025_supp/nc_stages/approvals.md').open('a',encoding='utf-8') as f:
    f.write('\n- 研究者批准独立封存脚本；train_pack仅2019–2022；2023/2024特征与原始结局字段独立封存，不生成派生标签，不用于选择或建模，S6前不上传、不读取。清洗规则为固定代码，标准化仅拟合2019–2021。封存完成时间：'+now()+'；sealed_test_pack清单SHA256：'+manifest_sha+'。\n')
    for item in inventory:f.write('  - '+item['file']+'；SHA256：'+item['sha256']+'\n')
print('sealed_test_pack generated. File rows/fields/SHA256 recorded locally; no test labels or clinical summaries produced.',flush=True)
