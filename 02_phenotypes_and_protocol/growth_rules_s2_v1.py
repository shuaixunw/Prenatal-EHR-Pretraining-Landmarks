"""Pure external-reference birthweight percentile phenotype rules; no I/O.

Chinese GA bins: completed weeks, confirmed in Zong2021 Methods.
No extrapolation and no interpolation; INTERGROWTH uses published exact days.
Not a clinical adjudication of fetal growth restriction, live birth or anomalies.
"""
import numpy as np
import pandas as pd
VERSION='s2_growth_china2021_completedweek_ig21_exactday_v1'
def apply_growth(labels,china,international):
    out=labels.copy()
    for tag,ref,key in [('china2021',china,'ga_week'),('ig21',international,'ga_day')]:
        assert not ref.duplicated(['sex',key]).any()
        lookup=ref.set_index(['sex',key])
        age=np.floor(out.delivery_ga_day/7) if key=='ga_week' else out.delivery_ga_day
        keys=pd.MultiIndex.from_arrays([out.infant_sex,age])
        p10=pd.Series(lookup.p10_g.reindex(keys).to_numpy(),index=out.index)
        p90=pd.Series(lookup.p90_g.reindex(keys).to_numpy(),index=out.index)
        valid=p10.notna()&p90.notna()&out.birth_weight_g.gt(0)&np.isfinite(out.birth_weight_g)
        if 'birth_weight_g_source_conflict' in out:valid&=~out.birth_weight_g_source_conflict
        if 'infant_sex_source_conflict' in out:valid&=~out.infant_sex_source_conflict
        out['growth_'+tag+'_ascertained']=valid
        for endpoint,hit in [('sga',out.birth_weight_g.lt(p10)),('lga',out.birth_weight_g.gt(p90))]:
            out[endpoint+'_'+tag]=pd.Series(hit,index=out.index,dtype='boolean').where(valid,pd.NA)
        out['growth_'+tag+'_p10_g']=p10.where(valid)
        out['growth_'+tag+'_p90_g']=p90.where(valid)
    out['sga_lga_status']='EXTERNAL_PERCENTILE_PHENOTYPE_CHINA2021_PRIMARY_IG21_SENSITIVITY'
    out['growth_rule_version']=VERSION
    return out
