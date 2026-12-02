"""S2 proposed clinical definitions. Pure function, no file access or test data.

Compose with frozen S1 derive/text rules, then call refine(). SGA/LGA deliberately
pending investigator's external reference choice. Window is inclusive 24+0--28+0.
"""
import numpy as np
import pandas as pd
VERSION='s2_clinical_proposal_v1_24plus0_to_28plus0'
WINDOWS={'main_24_28':(168,196),'sensitivity_24_28plus6':(168,202),'sensitivity_after24':(168,float('inf'))}
def refine(base,dynamic,feature_ids):
    out=base.copy()
    idx=[feature_ids.index('L1_ogtt_'+h) for h in ['0h','1h','2h']]
    q=dynamic[dynamic.feature_index.isin(idx)]
    assert not q.duplicated(['pregnancy_seq','feature_index','measurement_ga_day']).any()
    wide=q.pivot(index=['pregnancy_seq','measurement_ga_day'],columns='feature_index',values='value').reindex(columns=idx)
    available=q.pivot(index=['pregnancy_seq','measurement_ga_day'],columns='feature_index',values='available_ga_day').reindex(columns=idx)
    full=wide.notna().all(axis=1)&np.isfinite(wide).all(axis=1)
    # Nonpositive glucose cannot define a complete, valid panel; no new imputation.
    full&=wide.gt(0).all(axis=1)
    panel=wide.loc[full].copy()
    panel['panel_available_ga_day']=available.loc[full].max(axis=1)
    panel['positive']=panel[idx[0]].ge(5.1)|panel[idx[1]].ge(10)|panel[idx[2]].ge(8.5)
    first_any=panel[panel.positive].reset_index().groupby('pregnancy_seq').panel_available_ga_day.min()
    out['ogtt_any_first_abnormal_available_ga_day']=out.pregnancy_seq.map(first_any)
    # S1's suspected-overt flag is retained exactly; no new clinical exclusions.
    for name,(low,high) in WINDOWS.items():
        ga=panel.index.get_level_values('measurement_ga_day')
        sub=panel[(ga>=low)&(ga<=high)]
        complete=out.pregnancy_seq.isin(sub.index.get_level_values(0))
        positive=out.pregnancy_seq.isin(sub[sub.positive].index.get_level_values(0))
        eligible=complete&~out.suspected_overt_diabetes
        out['gdm_'+name]=pd.Series(positive,index=out.index,dtype='boolean').where(eligible,pd.NA)
        out['ogtt_complete_'+name]=complete
        first=sub[sub.positive].reset_index().groupby('pregnancy_seq').panel_available_ga_day.min()
        out['gdm_'+name+'_first_available_ga_day']=out.pregnancy_seq.map(first)
    out['sptb_37_text_supported']=out.sptb_37&out.spontaneous_text&~out.induction_text
    out['s2_label_rule_version']=VERSION
    return out
