"""Approved clock groups and vectorized original R08 definition; no file I/O."""
import numpy as np
import pandas as pd

def observed(d, cut):
    keep=np.isfinite(d.normalized_value)&np.isfinite(d.measurement_ga_day)&np.isfinite(d.available_ga_day)&d.measurement_ga_day.lt(cut)&d.available_ga_day.lt(cut)&d.available_ga_day.ge(d.measurement_ga_day)
    return d.loc[keep].sort_values(['pregnancy_seq','available_ga_day','feature_index'],kind='stable').copy()

def grouped_jitter(dynamic, static, documents, bound, seed, ogtt):
    """Offsets keyed by ORIGINAL clocks, invariant to input row permutations."""
    assert bound in (3,7) and seed in range(6301,6306)
    d=dynamic.copy();s=static.copy();o=documents.copy()
    # Use the smallest OGTT component index for its original feature-order position.
    key=pd.DataFrame({'p':d.pregnancy_seq.to_numpy(),'f':np.where(d.feature_index.isin(ogtt),min(ogtt),d.feature_index),'m':d.measurement_ga_day.to_numpy()})
    groups=key.drop_duplicates().sort_values(['p','f','m'],kind='stable').reset_index(drop=True)
    groups['delta']=np.random.Generator(np.random.PCG64(seed)).integers(-bound,bound+1,len(groups))
    shift=key.merge(groups,on=['p','f','m'],how='left',sort=False,validate='many_to_one').delta.to_numpy()
    for col in ('measurement_ga_day','available_ga_day'):d[col]=d[col].to_numpy()+shift
    order=np.lexsort((s.feature_index.to_numpy(),s.pregnancy_seq.to_numpy()))
    delta=np.empty(len(s),np.int64);delta[order]=np.random.Generator(np.random.PCG64(seed+1000000)).integers(-bound,bound+1,len(s))
    for col in ('available_ga_day','strict_available_ga_day'):
        if col in s:s[col]=s[col].to_numpy()+delta
    fields=sorted(x for x in o.columns if x.endswith('_document_ga_day'))
    if fields:
        clocks=o[['pregnancy_seq']+fields].melt(id_vars='pregnancy_seq',var_name='field',value_name='day')
        clocks=clocks[np.isfinite(clocks.day)]
        g=clocks[['pregnancy_seq','day']].drop_duplicates().sort_values(['pregnancy_seq','day'],kind='stable')
        g['delta']=np.random.Generator(np.random.PCG64(seed+2000000)).integers(-bound,bound+1,len(g))
        clocks=clocks.merge(g,on=['pregnancy_seq','day'],validate='many_to_one',sort=False)
        clocks['shifted']=clocks.day+clocks.delta
        wide=clocks.pivot(index='pregnancy_seq',columns='field',values='shifted').reindex(o.pregnancy_seq)
        for col in fields:
            if col in wide:o[col]=wide[col].to_numpy()
    np.testing.assert_array_equal(d.available_ga_day-d.measurement_ga_day,dynamic.available_ga_day-dynamic.measurement_ga_day)
    return d,s,o

def add_grid_fast(dynamic, cut, mode, week_median, global_median, scaling, ids):
    """Identical to add_grid oracle, vectorized across pregnancy within feature/grid."""
    h=observed(dynamic,cut);h['pseudo']=False
    index=pd.Index(ids);n=len(index);parts=[]
    assert index.is_unique and mode in ('gestweek_median','forward_LOCF')
    grouped={int(k):v for k,v in h.groupby('feature_index',sort=False)}
    for fid in range(52):
        q=grouped.get(fid)
        if q is None:
            row=np.empty(0,np.int64);a=m=v=np.empty(0,float)
        else:
            row=index.get_indexer(q.pregnancy_seq);assert (row>=0).all()
            a=q.available_ga_day.to_numpy();m=q.measurement_ga_day.to_numpy();v=q.value.to_numpy()
        # Stable original order resolves exact m/a ties, as in original pandas oracle.
        rank_order=np.lexsort((np.arange(len(row)),a,m));ordered_rows=row[rank_order]
        for day in range(56,int(cut),7):
            recent=np.bincount(row[(a>=day-7)&(a<day)],minlength=n)>0
            fill=np.full(n,np.nan)
            if mode=='gestweek_median':fill[:]=week_median.get((fid,day//7),global_median.get(fid,np.nan))
            else:
                good=(a[rank_order]<day)&(m[rank_order]<day)
                best=np.full(n,-1,np.int64)
                np.maximum.at(best,ordered_rows[good],np.flatnonzero(good))
                has=best>=0;fill[has]=v[rank_order[best[has]]]
            take=np.flatnonzero(~recent&np.isfinite(fill))
            if not len(take):continue
            sc=scaling[fid];sd=sc['sd'] if sc['sd'] else 1.
            parts.append(pd.DataFrame({'pregnancy_seq':index.to_numpy()[take],'feature_index':fid,'value':fill[take],'normalized_value':((fill[take]-sc['mean'])/sd).astype(np.float32),'measurement_ga_day':float(day),'available_ga_day':float(day),'pseudo':True}))
    if parts:h=pd.concat([h,*parts],ignore_index=True)
    return h.sort_values(['pregnancy_seq','available_ga_day','feature_index'],kind='stable')

def arrays(c,d,st,cut,strict=False):
    index=pd.Index(c.pregnancy_seq);h=observed(d,cut)
    row=index.get_indexer(h.pregnancy_seq);assert (row>=0).all()
    order=np.lexsort((np.arange(len(row)),h.feature_index.to_numpy(),h.available_ga_day.to_numpy(),row));h=h.iloc[order];row=row[order]
    counts=np.bincount(row,minlength=len(c));starts=np.r_[0,np.cumsum(counts)].astype(np.int64)
    name='strict_available_ga_day' if strict else 'available_ga_day'
    static=np.zeros((len(c),27),np.float32);sa=np.zeros_like(static);known=np.zeros(static.shape,bool)
    q=st[np.isfinite(st.normalized_value)&np.isfinite(st[name])&st[name].lt(cut)]
    rr=index.get_indexer(q.pregnancy_seq);fi=q.feature_index.to_numpy(int);assert (rr>=0).all()
    static[rr,fi]=q.normalized_value;sa[rr,fi]=q[name];known[rr,fi]=True
    return dict(fid=h.feature_index.to_numpy(np.int64),value=h.normalized_value.to_numpy(np.float32),measurement=h.measurement_ga_day.to_numpy(np.float32),available=h.available_ga_day.to_numpy(np.float32),starts=starts,static=static,static_available=sa,static_known=known)
