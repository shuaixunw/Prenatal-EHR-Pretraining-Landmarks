"""Fixed semantic unit inference for named dimensionless Doppler ratios only."""
from cleaning_rules import clean_candidates as base_clean,daily_merge,scalar_sac
import numpy as np
RULE_VERSION='s1_explicit_unit_plus_named_dimensionless_ratios_v2'
def clean_candidates(d):
    d=d.copy()
    inferred=d.feature_id.isin(['L1_umbilical_artery_ri','L1_umbilical_artery_sd'])&d.unit_status.eq('missing_unit')&d.parse_status.eq('exact_numeric')&d.standard_value.isna()&np.isfinite(d.numeric_value)
    # RI=(S-D)/S and S/D are intrinsically dimensionless. This does not infer
    # mm/cm or identify fasting glucose from generic glucose measurements.
    d.loc[inferred,'standard_value']=d.loc[inferred,'numeric_value']
    d=base_clean(d)
    d['flags']=d['flags']+2*inferred.astype('int16')
    return d
