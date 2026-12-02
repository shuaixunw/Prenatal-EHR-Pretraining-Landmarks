"""Main S1 data branch: only 2019--2022; all test fields are sealed separately."""
from s1_common import *
c=dev_clock()
ref=path('v026/inputs/clinical_rebuild/outputs/_work/cohort.parquet')
old=pq.read_table(ref,columns=['pregnancy_id','patient_id']).to_pandas().set_index('pregnancy_id')
old=old.reindex(c.pregnancy_id)
conflict=old.patient_id.notna().to_numpy()&old.patient_id.astype(str).ne(c.patient_id.to_numpy()).to_numpy()
identity_excluded=c.loc[conflict,['pregnancy_id','patient_id']].copy()
parquet(LOCAL/'excluded_identity_conflicts.parquet',identity_excluded)
summary=[dict(reason='missing_approved_clock',excluded_n=int(c.anchor_level.eq(0).sum())),dict(reason='maternal_identity_conflict',excluded_n=int(conflict.sum()))]
c=c[c.anchor_level.gt(0)&~conflict].copy().reset_index(drop=True)
# Random serials do not encode old IDs, source order, dates or outcomes.
rng=np.random.default_rng(20261021)
c['pregnancy_seq']=rng.permutation(np.arange(10000000,10000000+len(c),dtype=np.int64))
parquet(LOCAL/'development_mapping.parquet',c)
assert c.groupby('patient_id').split.nunique().le(1).all(), 'STOP: maternal cross-partition leakage'
summary.append(dict(reason='retained_2019_2022',excluded_n=len(c)))
table('development_flow.csv',summary)
sp=path('processed_data/cohorts/static27_84927.parquet')
# Filter by approved development IDs before values leave Arrow.
sv=ds.dataset(sp).to_table(filter=ds.field('pregnancy_id').isin(c.pregnancy_id.tolist())).to_pandas()
cfg=json.loads(path('processed_data/config/active_static_features.json').read_text('utf-8'))
features=[x for x in cfg['columns'] if x not in ['pregnancy_id','patient_id']]
assert len(features)==27
sv=sv.set_index('pregnancy_id').reindex(c.pregnancy_id)
prov=[]
for name in ['static24_84927_provenance.parquet','static27_84927_anthropometry_provenance.parquet']:
    p=path('processed_data/cohorts/'+name)
    z=ds.dataset(p).to_table(filter=ds.field('pregnancy_id').isin(c.pregnancy_id.tolist()),columns=['pregnancy_id','feature','value','observed_at','within_pregnancy_value_conflict']).to_pandas()
    prov.append(z)
z=pd.concat(prov,ignore_index=True);z.observed_at=pd.to_datetime(z.observed_at)
first=z.groupby('pregnancy_id').observed_at.min().reindex(c.pregnancy_id)
first=pd.concat([first.reset_index(drop=True),c.prenatal_lmp_known_at.reset_index(drop=True)],axis=1).min(axis=1)
rows=[];quality=[];normal=[]
for fi,f in enumerate(features):
    p=z[z.feature.eq(f)].sort_values('observed_at').drop_duplicates('pregnancy_id').set_index('pregnancy_id').reindex(c.pregnancy_id)
    values=pd.to_numeric(sv[f],errors='coerce').to_numpy(dtype=float)
    observed=pd.to_datetime(p.observed_at).reset_index(drop=True)
    sourcega=(observed-c.anchor_date).dt.days
    main=sourcega if f in ['height_cm','prepreg_weight_kg','prepreg_bmi'] else (first-c.anchor_date).dt.days
    rows.append(pd.DataFrame({'pregnancy_seq':c.pregnancy_seq.to_numpy(),'feature_index':fi,'value':values,'available_ga_day':main.to_numpy(),'strict_available_ga_day':sourcega.to_numpy(),'source_conflict':p.within_pregnancy_value_conflict.fillna(False).to_numpy(dtype=bool)}))
    training=c.year.le(2021).to_numpy()&np.isfinite(values)
    a=values[training];mean=float(a.mean()) if len(a) else None;sd=float(a.std()) if len(a) else None
    normal.append(dict(feature_index=fi,feature=f,fit_years=[2019,2020,2021],n=int(training.sum()),mean=mean,sd=sd,constant=bool(sd==0) if sd is not None else None))
    quality.append(dict(feature=f,denominator_n=len(c),missing_n=int(np.isnan(values).sum()),missing_pct=100*np.isnan(values).mean(),main_beforeL14_n=int((np.isfinite(values)&main.lt(98).fillna(False)).sum()),strict_beforeL14_n=int((np.isfinite(values)&sourcega.lt(98).fillna(False)).sum())))
static=pd.concat(rows,ignore_index=True).sort_values(['pregnancy_seq','feature_index'])
parquet(LOCAL/'static_long.parquet',static)
table('static_availability.csv',quality)
js(LOCAL/'static_standardization.json',normal)
js(OUT/'static_feature_dictionary.json',{'features':features,'stable_facts_rule':'available from earliest observed prenatal/static documentation; stable prepregnancy facts assumed known at first visit, not earlier','anthropometry_rule':'source documentation time only','strict_rule':'all features by their own source documentation','normalization_fit_years':[2019,2020,2021]})
finish('static',{'retained_development_validation_n':len(c),'no_test_values_loaded':True,'identity_conflict_n_suppressed':safe_n(int(conflict.sum()))})
log('Development/validation identity checks and static availability complete; no test values read.')
