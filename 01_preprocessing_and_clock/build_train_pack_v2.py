"""Date/identifier/text-free training package, years 2019--2022 only."""
from s1_common import *
PACK=S1/'train_pack_v2';PACK.mkdir(exist_ok=False)
c=pd.read_parquet(LOCAL/'development_mapping.parquet');assert c.year.le(2022).all()
d=pd.read_parquet(S1/'local/build_v2/dynamic_clean.parquet')
s=pd.read_parquet(LOCAL/'static_long_v2.parquet')
features=json.loads((OUT/'static_feature_dictionary.json').read_text('utf-8'))['features']
first=d.groupby('pregnancy_seq').available_ga_day.min()
# Main stable-fact assumption is first prenatal encounter, including an earlier
# ultrasound/lab encounter; strict rule retains each feature's source knowledge.
stable=~s.feature_index.isin([features.index(x) for x in ['height_cm','prepreg_weight_kg','prepreg_bmi']])
early=s.pregnancy_seq.map(first)
s.loc[stable,'available_ga_day']=pd.concat([s.loc[stable,'available_ga_day'],early[stable]],axis=1).min(axis=1)
scalers=json.loads((LOCAL/'static_standardization_v2.json').read_text('utf-8'));dynscalers=json.loads((S1/'local/build_v2/dynamic_standardization.json').read_text('utf-8'))
for frame,sc in [(s,scalers),(d,dynscalers)]:
    means={a['feature_index']:a['mean'] for a in sc};sd={a['feature_index']:a['sd'] for a in sc}
    frame['normalized_value']=(frame.value-frame.feature_index.map(means))/frame.feature_index.map(sd).replace(0,1)
    frame['normalized_value']=frame.normalized_value.astype('float32')
    assert np.isfinite(frame.normalized_value[frame.value.notna()]).all()
mothermap={p:i for i,p in enumerate(c.patient_id.unique())};perm=np.random.default_rng(20261022).permutation(len(mothermap))+40000000
mothermap={p:int(perm[i]) for p,i in mothermap.items()}
meta=c[['pregnancy_seq','year','split','anchor_level','crl_redated','redating_days','s8_early_anchor_eligible','maternal_fetal_concordance_eligible','anchor_known_ga_days']].copy()
meta['mother_seq']=c.patient_id.map(mothermap)
parquet(LOCAL/'mother_serial_mapping_v2.parquet',pd.DataFrame({'patient_id':list(mothermap),'mother_seq':list(mothermap.values())}))
labels=pd.read_parquet(S1/'local/labels_v3/outcomes_development.parquet')
labels=labels.drop(columns=['pregnancy_id','anchor_date','delivery_date'])
parquet(PACK/'cohort_split.parquet',meta.sort_values('pregnancy_seq'))
parquet(PACK/'static.parquet',s.sort_values(['pregnancy_seq','feature_index']))
parquet(PACK/'dynamic.parquet',d.sort_values(['pregnancy_seq','measurement_ga_day','feature_index']))
parquet(PACK/'outcomes.parquet',labels.sort_values('pregnancy_seq'))
js(PACK/'standardization.json',{'fit_years':[2019,2020,2021],'static':scalers,'dynamic':dynscalers})
js(PACK/'feature_dictionary.json',{'static':features,'dynamic':json.loads((S1/'outputs/build_v2/dynamic_feature_dictionary.json').read_text('utf-8'))})
labelpath=Path(__file__).with_name('label_rules_s1_v3.py')
files=[]
for p in sorted(PACK.iterdir()):
    item={'file':p.name,'sha256':sha(p),'bytes':p.stat().st_size}
    if p.suffix=='.parquet':pf=pq.ParquetFile(p);item.update(rows=pf.metadata.num_rows,fields=pf.schema_arrow.names)
    files.append(item)
js(PACK/'manifest.json',{'created_at':now(),'years':[2019,2020,2021,2022],'clinical_definition_status':'S1 candidate labels awaiting S2 approval; not preregistration','label_code_sha256':sha(labelpath),'text_rules_sha256':sha(labelpath.with_name('text_rules_s1.py')),'cleaning_code_sha256':sha(labelpath.with_name('cleaning_rules_v2.py')),'base_cleaning_sha256':sha(labelpath.with_name('cleaning_rules.py')),'files':files,'total_file_bytes_excluding_manifest':sum(x['bytes'] for x in files),'patient_serial_seed':20261021,'mother_serial_seed':20261022,'original_ids_dates_raw_text_present':False,'all_standardization_fit_on_training_years_only':True})
table('train_pack_v2_files.csv',[dict(file=x['file'],rows_n=x.get('rows',np.nan),bytes_n=x['bytes'],sha256=x['sha256']) for x in files])
table('static_final_availability_v2.csv',[dict(feature=name,denominator_n=len(c),available_L14_n=int(s[s.feature_index.eq(i)&s.value.notna()&s.available_ga_day.lt(98)].pregnancy_seq.nunique()),strict_available_L14_n=int(s[s.feature_index.eq(i)&s.value.notna()&s.strict_available_ga_day.lt(98)].pregnancy_seq.nunique())) for i,name in enumerate(features)])
finish('train_pack_v2',{'contains_test_data':False,'pack_bytes':sum(x['bytes'] for x in files),'all_files_sorted':True})
log('Date/identifier/text-free train_pack built; development and validation only.')
