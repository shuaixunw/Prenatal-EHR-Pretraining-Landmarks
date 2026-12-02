"""Reproduce S2 coverage and definition comparisons; all patients 2019--2022.

Legacy reference files are predicate-filtered to development IDs before conversion.
No sealed pack access. Shareable CSV cells with counts below five are suppressed.
"""
from s2_common import *
from label_rules_s2_v1 import refine,VERSION
from itertools import combinations
t0=stamp();inputs=[]
def record(p):inputs.append(dict(path=str(p),sha256=sha(p)))
c,o=development();N=len(c)
f=json.loads((PACK/'feature_dictionary.json').read_text('utf-8'))['dynamic']['features']
assert len(f)==52
fids=[a['feature_id'] for a in f]
for n in ['cohort_split.parquet','outcomes.parquet','dynamic.parquet','feature_dictionary.json','manifest.json']:record(PACK/n)
# Reduce full longitudinal table to earliest available numeric value per indicator.
first=np.full((N,52),np.inf,dtype=np.float64);ids=pd.Index(c.pregnancy_seq)
ogtt=[];rows=0
for batch in pq.ParquetFile(PACK/'dynamic.parquet').iter_batches(batch_size=500000):
    d=batch.to_pandas();loc=ids.get_indexer(d.pregnancy_seq);assert (loc>=0).all()
    assert np.isfinite(d.value).all()
    when=np.maximum(d.measurement_ga_day.to_numpy(),d.available_ga_day.to_numpy())
    np.minimum.at(first,(loc,d.feature_index.to_numpy()),when)
    ogtt.append(d[d.feature_index.isin([29,30,31])]);rows+=len(d)
dynamic=pd.concat(ogtt,ignore_index=True)
res=refine(o,dynamic,fids)
res.to_parquet(LOCAL/'labels_2019_2022_s2_proposed.parquet',index=False,compression='zstd')
cov=[];core=[];summ=[]
coreidx=[fids.index(x) for x in ['L1_hb','L1_plt','L1_alt','L1_creatinine','L1_hba1c','L1_tsh']]
groups=[('all_2019_2022',np.ones(N,dtype=bool)),('development_2019_2021',c.year.le(2021).to_numpy()),('validation_2022',c.year.eq(2022).to_numpy())]+[(str(y),c.year.eq(y).to_numpy()) for y in range(2019,2023)]
for group,mask in groups:
    total=int(mask.sum())
    for lm in [10,12,14,16,20,24,28]:
        avail=first[mask]<7*lm
        n=int(avail[:,coreidx].all(axis=1).sum())
        core.append(dict(group=group,landmark=lm,denominator_n=total,complete_core_n=n,complete_core_pct=pct(n,total)))
        for j,a in enumerate(f):
            n=int(avail[:,j].sum())
            cov.append(dict(group=group,landmark=lm,feature_id=a['feature_id'],feature_name=a['display_name_zh'],denominator_n=total,available_n=n,available_pct=pct(n,total)))
        summ.append(dict(group=group,landmark=lm,denominator_n=total,any_numeric_n=int(avail.any(axis=1).sum()),any_ultrasound_n=int(avail[:,:16].any(axis=1).sum()),any_lab_n=int(avail[:,16:].any(axis=1).sum()),mean_indicators=float(avail.sum(axis=1).mean())))
aggregate_csv('coverage_by_indicator.csv',cov);aggregate_csv('core_labs_coverage.csv',core);aggregate_csv('coverage_overview.csv',summ)
allcov=pd.DataFrame(cov);table=[]
for a in f:
    d=allcov[(allcov.group=='all_2019_2022')&allcov.feature_id.eq(a['feature_id'])]
    row=dict(feature_id=a['feature_id'],feature_name=a['display_name_zh'],unit=a['standard_unit'])
    for lm in [14,20,24]:row[f'L{lm}_pct']=d.loc[d.landmark.eq(lm),'available_pct'].iloc[0]
    table.append(row)
pd.DataFrame(table).to_csv(OUT/'coverage_52_L14_L20_L24.csv',index=False,encoding='utf-8-sig',mode='x')
# Read old phenotypes by development pregnancy IDs only, never test rows.
mp=S1/'local/build_v1/development_mapping.parquet';record(mp)
m=pd.read_parquet(mp,columns=['pregnancy_id','pregnancy_seq','year']);assert m.year.between(2019,2022).all()
lookup=m.set_index('pregnancy_seq').pregnancy_id;pid=res.pregnancy_seq.map(lookup)
def legacy(path,columns):
    record(path)
    z=ds.dataset(path).to_table(filter=ds.field('pregnancy_id').isin(m.pregnancy_id.tolist()),columns=['pregnancy_id']+columns).to_pandas().set_index('pregnancy_id')
    assert z.index.isin(m.pregnancy_id).all()
    return z
h=legacy(ROOT/'v026/inputs/clinical_rebuild/outputs/hdp_phenotype.parquet',['gestational_hypertension','preeclampsia','superimposed_preeclampsia','eclampsia','hellp_syndrome','chronic_hypertension'])
g=legacy(ROOT/'v026/inputs/clinical_rebuild/outputs/gdm_phenotype.parquet',['gdm_confirmed'])
old=legacy(ROOT/'processed_data/cohorts/cohort_84927.parquet',['sptb_algorithm'])
defs={
 'GDM':{'S1_lab_after24_unrestricted':res.gdm_lab_candidate.astype('boolean').where(res.gdm_lab_ascertained),
        'S2_lab_24plus0_28plus0_exclude_overt':res.gdm_main_24_28,
        'S2_lab_24plus0_28plus6_exclude_overt':res.gdm_sensitivity_24_28plus6,
        'S2_lab_after24_exclude_overt':res.gdm_sensitivity_after24,
        'S1_document_full_sources':res.gdm_documented,
        'legacy_document_restricted_sources':pid.map(g.gdm_confirmed).eq(1).fillna(False)},
 'HDP':{'S1_document_full_sources':res.hdp_documented,
        'legacy_document_restricted_sources':pid.map(h[['gestational_hypertension','preeclampsia','superimposed_preeclampsia','eclampsia','hellp_syndrome']].eq(1).any(axis=1)).fillna(False),
        'document_plus_legacy_chronic':res.hdp_documented|pid.map(h.chronic_hypertension).eq(1).fillna(False)},
 'PE':{'S1_document_full_sources':res.pe_documented,
       'legacy_document_restricted_sources':pid.map(h[['preeclampsia','superimposed_preeclampsia']].eq(1).any(axis=1)).fillna(False)},
 'sPTB':{'S1_newclock_algorithm37':res.sptb_37,'legacy_archived_algorithm37':pid.map(old.sptb_algorithm).astype('boolean'),
         'S2_text_supported37':res.sptb_37_text_supported,'S1_newclock_algorithm34':res.sptb_34,'S1_newclock_algorithm28':res.sptb_28}
}
events=[];pairs=[];cells=[]
for endpoint,variants in defs.items():
    for name,s in variants.items():
        for group,mask in groups:
            sub=s[mask];n=int(sub.notna().sum());pos=int(sub.fillna(False).sum())
            events.append(dict(endpoint=endpoint,definition=name,group=group,total_n=int(mask.sum()),ascertained_n=n,positive_n=pos,unknown_n=int(sub.isna().sum()),positive_pct=pct(pos,n),negative_meaning='absence of documentation is not confirmed absence' if 'document' in name else 'operational candidate definition'))
    for (na,a),(nb,b) in combinations(variants.items(),2):
        valid=a.notna()&b.notna();aa=a[valid].astype(bool);bb=b[valid].astype(bool);n=int(valid.sum())
        ns=[int((aa.eq(x)&bb.eq(y)).sum()) for x,y in [(False,False),(False,True),(True,False),(True,True)]]
        agree=ns[0]+ns[3];pobs=agree/n if n else np.nan
        pexp=(aa.mean()*bb.mean()+(1-aa.mean())*(1-bb.mean())) if n else np.nan
        pairs.append(dict(endpoint=endpoint,definition_a=na,definition_b=nb,common_ascertained_n=n,agree_n=agree,discordant_n=n-agree,agreement_pct=pct(agree,n),kappa=((pobs-pexp)/(1-pexp) if pexp<1 else np.nan) if min(ns)>=5 else 'suppressed_small_cell'))
        for (x,y),k in zip([(False,False),(False,True),(True,False),(True,True)],ns):cells.append(dict(endpoint=endpoint,definition_a=na,definition_b=nb,a_positive=str(x),b_positive=str(y),common_ascertained_n=n,cell_n=k))
aggregate_csv('candidate_definition_events.csv',events);aggregate_csv('definition_agreement.csv',pairs);aggregate_csv('definition_crosstabs.csv',cells)
changes=[]
for new,oldfield in [('gdm_main_24_28','gdm_lab_candidate'),('gdm_sensitivity_after24','gdm_lab_candidate')]:
    v=res[new];valid=v.notna();changes.append(dict(new_definition=new,old_definition=oldfield,ascertained_n=int(valid.sum()),positive_n=int(v.fillna(False).sum()),removed_positive_or_unascertained_n=int((res[oldfield]&(~valid|~v.fillna(False))).sum()),discordant_on_common_n=int((v[valid].astype(bool).ne(res.loc[valid,oldfield])).sum())))
aggregate_csv('label_changes_vs_S1.csv',changes)
# Landmark risk sets are operational: known documentation is not true onset.
risk=[]
for lm in [14,20,24]:
    for endpoint,col in [('GDM','gdm_main_24_28'),('HDP','hdp_documented'),('PE','pe_documented'),('sPTB37','sptb_37'),('sPTB34','sptb_34'),('sPTB28','sptb_28')]:
        at_risk=res.delivery_ga_day.ge(7*lm)&res[col].notna()
        known=pd.Series(False,index=res.index)
        if endpoint in ['GDM','HDP','PE']:
            dcol={'GDM':'gdm_documented_document_ga_day','HDP':'hdp_documented_document_ga_day','PE':'pe_documented_document_ga_day'}[endpoint]
            known=res[dcol].lt(7*lm)
            if endpoint=='GDM':known|=res.ogtt_any_first_abnormal_available_ga_day.lt(7*lm)
            at_risk&=~known
        for group,mask in groups:
            k=at_risk&mask;n=int(k.sum());pos=int(res.loc[k,col].fillna(False).sum());avail=first[k.to_numpy()]<7*lm
            risk.append(dict(group=group,landmark=lm,endpoint=endpoint,riskset_n=n,events_n=pos,known_before_landmark_excluded_n=int((known&mask).sum()),any_numeric_n=int(avail.any(axis=1).sum()),mean_indicators=float(avail.sum(axis=1).mean()) if n else np.nan,onset_limit='documentation/complete-panel availability only; unknown biological onset retained' if endpoint in ['GDM','HDP','PE'] else 'delivery-time operational risk set'))
aggregate_csv('landmark_risksets.csv',risk)
status={'time_started':t0,'time_finished':stamp(),'years_allowed':[2019,2020,2021,2022],'test_data_read':False,'dynamic_rows_scanned_n':rows,'pregnancies_n':N,'definition_status':'PROPOSED_AWAIT_S2_APPROVAL','growth_standard':'AWAIT_INVESTIGATOR_SELECTION','label_version':VERSION,'label_code_sha256':sha(S2/'scripts/label_rules_s2_v1.py'),'label_dependencies':{p.name:sha(p) for p in [S1/'scripts/label_rules_s1_v3.py',S1/'scripts/text_rules_s1.py']},'inputs':inputs,'script_sha256':sha(Path(__file__)),'output_labels_sha256':sha(LOCAL/'labels_2019_2022_s2_proposed.parquet')}
write_json(OUT/'analysis_run_manifest.json',status)
print('S2 development-only coverage and definition comparisons complete; sealed packs not opened.')
