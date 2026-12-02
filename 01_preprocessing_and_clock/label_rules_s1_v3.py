"""Deterministic S1 candidate labels, shared verbatim at eventual S6.

S2 must approve clinical definitions. Test sealing never imports/calls this file.
No undocumented negative is claimed to be a confirmed disease-free patient.
"""
import re
import numpy as np
import pandas as pd
VERSION='s1_candidates_current_admission_and_discharge_v3'
from text_rules_s1 import parse_document
IATRO_PAT=r'重度子痫前期|重度先兆子痫|子痫前期.*重度|重度妊娠期高血压|重度高血压|妊娠期肝内胆汁淤积|ICP|前置胎盘|胎盘早剥|羊水过少|胎儿宫内生长受限|宫内生长受限|FGR|IUGR|双胎|三胎|多胎|双绒|双羊|多胎妊娠'
PATTERNS={'gdm_documented':r'妊娠期糖尿病|妊娠糖尿病|\bGDM\b','hdp_documented':r'妊娠期高血压|妊娠高血压|子痫|HELLP|先兆子痫','pe_documented':r'子痫前期|先兆子痫|重度先兆子痫','prom_documented':r'胎膜早破|\bPROM\b|\bPPROM\b','spontaneous_text':r'临产|宫缩|先兆早产|早产临产|胎膜早破|\bPROM\b|\bPPROM\b','induction_text':r'引产|终止妊娠','icp_documented':r'妊娠期肝内胆汁淤积|\bICP\b'}
def derive(c,diagnoses,surgery,dynamic,feature_ids):
    out=c[['pregnancy_id','pregnancy_seq','year','split','anchor_date','delivery_date']].copy().set_index('pregnancy_id')
    out['delivery_ga_day']=(out.delivery_date-out.anchor_date).dt.days
    dxcols=[x for x in diagnoses if x=='出院诊断名称' or re.fullmatch(r'出院诊断\d+',x) or 'icde' in x.lower() or x in ['初步诊断','诊断1','诊断2','诊断3','诊断4','诊断5','诊断6']]
    dx=diagnoses.copy();text=dx[dxcols].fillna('').agg('；'.join,axis=1)
    dx['_diagnosis_known_day']=pd.NaT
    for col in ['出院时间','病案首页病历时间','分娩结局病历时间']:
        if col in dx:dx['_diagnosis_known_day']=dx['_diagnosis_known_day'].fillna(pd.to_datetime(dx[col],format='mixed',errors='coerce').dt.normalize())
    current=dx.source_type.isin(['admission_current_diagnoses','prenatal_current_diagnoses'])
    dx.loc[current,'_diagnosis_known_day']=dx.loc[current,'_record_day']
    # Labels can use postdelivery discharge documentation; this raw text NEVER
    # enters model predictors. The recorded document time is not disease onset.
    for name,pat in PATTERNS.items():
        hit=text.str.contains(pat,case=False,na=False)
        if name in ['gdm_documented','hdp_documented','pe_documented']:
            wanted={'gdm_documented':{'gdm_text'},'hdp_documented':{'gestational_hypertension_text','preeclampsia_text','superimposed_text','eclampsia','hellp'},'pe_documented':{'preeclampsia_text','superimposed_text'}}[name]
            hit=text.map(lambda t:bool(parse_document(t,'diagnosis') & wanted))
        ids=set(dx.loc[hit,'pregnancy_id']);out[name]=out.index.isin(ids)
        first=dx.loc[hit].groupby('pregnancy_id')._diagnosis_known_day.min().reindex(out.index)
        out[name+'_document_ga_day']=(first-out.anchor_date).dt.days
    out['iatrogenic_dx_hit']=out.index.isin(set(dx.loc[text.str.contains(IATRO_PAT,case=False,na=False)&dx.source_type.eq('raw_integrated'),'pregnancy_id']))
    cs=surgery['剖宫产'].fillna('').astype(str).str.contains(r'(?:^|[^0-9])1(?:[^0-9]|$)|是|剖宫产',regex=True)
    distress=surgery['手术指征'].fillna('').str.contains(r'胎窘|胎儿窘迫',regex=True)
    out['iatrogenic_surgery_hit']=out.index.isin(set(surgery.loc[cs&distress,'pregnancy_id']))
    iatro=out.iatrogenic_dx_hit|out.iatrogenic_surgery_hit
    for wk in [37,34,28]:out[f'sptb_{wk}']=out.delivery_ga_day.lt(wk*7)&~iatro
    out['iatrogenic_ptb']=out.delivery_ga_day.lt(259)&iatro
    out['pprom_candidate']=out.prom_documented&out.delivery_ga_day.lt(259)
    out['pprom_confirmed']=pd.Series(pd.NA,index=out.index,dtype='boolean')
    # OGTT: explicit named 0/1/2-hour measurements on the same measurement day.
    # Dose and true prelabor rupture sequence are not inferred from values.
    ogtt_fids=['L1_ogtt_0h','L1_ogtt_1h','L1_ogtt_2h']
    idx=[feature_ids.index(x) for x in ogtt_fids]
    q=dynamic[dynamic.feature_index.isin(idx)]
    wide=q.pivot(index=['pregnancy_seq','measurement_ga_day'],columns='feature_index',values='value').reindex(columns=idx)
    complete=wide.notna().all(axis=1)
    triplets=wide.loc[complete].copy()
    out['ogtt_complete_any']=out.pregnancy_seq.isin(set(triplets.index.get_level_values(0)))
    screened=triplets[triplets.index.get_level_values(1).to_numpy()>=168]
    out['ogtt_complete_after24']=out.pregnancy_seq.isin(set(screened.index.get_level_values(0)))
    inwindow=triplets[(triplets.index.get_level_values(1).to_numpy()>=168)&(triplets.index.get_level_values(1).to_numpy()<203)]
    out['ogtt_complete_24_28']=out.pregnancy_seq.isin(set(inwindow.index.get_level_values(0)))
    abnormal=(screened[idx[0]].ge(5.1)|screened[idx[1]].ge(10.0)|screened[idx[2]].ge(8.5))
    out['gdm_lab_candidate']=out.pregnancy_seq.isin(set(screened.loc[abnormal].index.get_level_values(0)))
    first_bad=screened.loc[abnormal].reset_index().groupby('pregnancy_seq').measurement_ga_day.min()
    out['gdm_lab_first_abnormal_measurement_ga_day']=out.pregnancy_seq.map(first_bad)
    out['gdm_lab_ascertained']=out.ogtt_complete_after24
    overtidx=[feature_ids.index('L1_fasting_glucose'),feature_ids.index('L1_hba1c')]
    early=dynamic[dynamic.feature_index.isin(overtidx)&dynamic.measurement_ga_day.lt(140)&dynamic.available_ga_day.lt(140)]
    yes=(early.feature_index.eq(overtidx[0])&early.value.ge(7))|(early.feature_index.eq(overtidx[1])&early.value.ge(6.5))
    out['suspected_overt_diabetes']=out.pregnancy_seq.isin(set(early.loc[yes,'pregnancy_seq']))
    out['overt_diabetes_assessed']=out.pregnancy_seq.isin(set(early.pregnancy_seq))
    out['gdm_confidence']=np.select([out.gdm_lab_ascertained&out.gdm_lab_candidate.eq(out.gdm_documented),out.gdm_lab_ascertained&out.gdm_lab_candidate.ne(out.gdm_documented),out.gdm_documented],['lab_document_agree','lab_document_discordant','document_only'],default='unascertained')
    out['sptb_confidence']=np.select([out.sptb_37&out.spontaneous_text&~out.induction_text,out.sptb_37&(out.induction_text|~out.spontaneous_text)],['algorithm_plus_spontaneous_text','algorithm_only_or_conflict'],default='not_algorithm_sptb')
    out['hdp_confidence']=np.where(out.hdp_documented,'document_only_no_BP_confirmation','no_documented_positive_not_confirmed_negative')
    out['label_rule_version']=VERSION
    return out.reset_index()
