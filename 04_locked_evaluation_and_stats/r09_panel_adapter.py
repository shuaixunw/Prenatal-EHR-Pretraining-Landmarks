"""Preserve ORIGINAL OGTT-panel identity under the approved grouped clock shift.

Different original tests must not merge if their perturbed days coincide.
Every clinical classification is still made by the unchanged frozen S2 function.
"""
import numpy as np,pandas as pd

def refine_original_panels(base,original,shifted,fids,refine):
    assert len(original)==len(shifted)
    np.testing.assert_array_equal(original.pregnancy_seq,shifted.pregnancy_seq)
    np.testing.assert_array_equal(original.feature_index,shifted.feature_index)
    np.testing.assert_array_equal(original.value,shifted.value)
    ogtt=[fids.index('L1_ogtt_'+x) for x in ['0h','1h','2h']];good=original.feature_index.isin(ogtt)
    keys=original.loc[good,['pregnancy_seq','measurement_ga_day']].copy()
    panels=keys.drop_duplicates().sort_values(['pregnancy_seq','measurement_ga_day'],kind='stable');panels['ordinal']=panels.groupby('pregnancy_seq',sort=False).cumcount()
    ordinals=keys.merge(panels,on=['pregnancy_seq','measurement_ga_day'],how='left',validate='many_to_one',sort=False).ordinal.to_numpy()
    q=shifted.loc[good].copy();q['_original_panel_ordinal']=ordinals
    if not len(q):return refine(base,q.drop(columns='_original_panel_ordinal'),fids)
    pieces=[refine(base,q.loc[q._original_panel_ordinal.eq(k)].drop(columns='_original_panel_ordinal'),fids) for k in sorted(q._original_panel_ordinal.unique())]
    out=pieces[0].copy()
    for name in ['main_24_28','sensitivity_24_28plus6','sensitivity_after24']:
        complete=np.logical_or.reduce([p['ogtt_complete_'+name].to_numpy(bool) for p in pieces]);eligible=np.logical_or.reduce([p['gdm_'+name].notna().to_numpy() for p in pieces]);positive=np.logical_or.reduce([p['gdm_'+name].fillna(False).to_numpy(bool) for p in pieces])
        out['ogtt_complete_'+name]=complete;out['gdm_'+name]=pd.Series(positive,index=out.index,dtype='boolean').where(eligible,pd.NA)
        field='gdm_'+name+'_first_available_ga_day';out[field]=pd.concat([p[field] for p in pieces],axis=1).min(axis=1)
    field='ogtt_any_first_abnormal_available_ga_day';out[field]=pd.concat([p[field] for p in pieces],axis=1).min(axis=1)
    return out
