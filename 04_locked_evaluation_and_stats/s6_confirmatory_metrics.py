"""Array-level confirmatory adapters for aligned frozen prediction panels."""
import numpy as np

from locked_scoring_executor import mother_weights
from paired_statistics import paired_p_value


def cluster_index(mothers, universe, n):
    mothers, universe = np.asarray(mothers), np.asarray(universe)
    if mothers.shape!=(n,) or universe.ndim!=1 or not len(universe) or (universe[1:]<=universe[:-1]).any():
        raise ValueError('INVALID_FROZEN_MOTHER_UNIVERSE')
    index=np.searchsorted(universe,mothers)
    if (index>=len(universe)).any() or not np.array_equal(universe[index],mothers):
        raise ValueError('MOTHER_NOT_IN_UNIVERSE')
    return index,len(universe)


def panel(values,n):
    values=np.asarray(values,dtype=float)
    if values.ndim!=2 or values.shape[1]!=n or not len(values) or not np.isfinite(values).all():
        raise ValueError('INVALID_FROZEN_PREDICTION_PANEL')
    return values


def inference(point, replicates):
    valid=np.asarray(replicates)[np.isfinite(replicates)]
    return {'status':'PASS','difference':float(point),
        'CI95':np.quantile(valid,[.025,.975]).tolist() if len(valid) else [None,None],
        'paired_p':float(paired_p_value(valid,point)) if len(valid) else None,
        'valid_replicates':int(len(valid)),'invalid_replicates':2000-int(len(valid)),
        'replicates':2000,'seed':6203}


def h1_mae(y,a3,control,mothers,universe):
    """Positive effect is lower MAE for A3. Arrays are on the same target rows."""
    y=np.asarray(y,dtype=float)
    if y.ndim!=1 or not np.isfinite(y).all():raise ValueError('INVALID_TRAJECTORY_TARGET')
    if len(y)<5 or len(np.unique(mothers))<5:return {'status':'NA_SMALL_CELL','metrics_suppressed':True}
    i,n=cluster_index(mothers,universe,len(y))
    e_a=np.abs(panel(a3,len(y))-y).mean(axis=0)
    e_b=np.abs(panel(control,len(y))-y).mean(axis=0)
    a,b=(np.bincount(i,weights=v,minlength=n) for v in (e_a,e_b))
    mass=np.bincount(i,minlength=n)
    diff=b-a
    def score(w):
        den=w@mass
        return float((w@diff)/den) if den>0 else np.nan
    result=inference(score(np.ones(n)),[score(w) for w in mother_weights(n)])
    result.update(a3_MAE=float(e_a.mean()), comparator_MAE=float(e_b.mean()),effect_direction='comparator_minus_A3')
    return result


def h4_rank_budget(y,a3,clinical,mothers,universe,anonymous_tie_key):
    """Candidate H4 route. Recompute the 10% rank cutoff on each cluster resample."""
    y=np.asarray(y)
    if y.ndim!=1 or not np.isin(y,(0,1)).all():raise ValueError('INVALID_GDM_TARGET')
    if min(int(y.sum()),len(y)-int(y.sum()))<5:return {'status':'NA_SMALL_CLASS_CELL','metrics_suppressed':True}
    i,n=cluster_index(mothers,universe,len(y))
    tie=np.asarray(anonymous_tie_key)
    if tie.shape!=y.shape or len(np.unique(tie))!=len(tie):raise ValueError('FROZEN_UNIQUE_TIE_KEYS_REQUIRED')
    a,b=panel(a3,len(y)),panel(clinical,len(y))
    if len(a)!=15 or len(b)!=5 or not all(((0<=p)&(p<=1)).all() for p in (a,b)):
        raise ValueError('FROZEN_15_AND_5_PROBABILITY_PANELS_REQUIRED')
    order_a=np.array([np.lexsort((tie,-p)) for p in a]);order_b=np.array([np.lexsort((tie,-p)) for p in b])
    def cover(order,w,k,positive):
        sorted_w=w[order]
        prior=np.cumsum(sorted_w,axis=1)-sorted_w
        used=np.minimum(sorted_w,np.maximum(k-prior,0))
        return float(np.mean(np.sum(used*y[order],axis=1)/positive))
    def estimate(multiplicity):
        w=multiplicity[i];positive=int(w@y);total=int(w.sum())
        if not 0<positive<total:return np.nan,np.nan
        budget=(total+9)//10
        return cover(order_a,w,budget,positive),cover(order_b,w,budget,positive)
    pa,pb=estimate(np.ones(n,dtype=int))
    draws=[aa-bb for aa,bb in (estimate(w) for w in mother_weights(n))]
    result=inference(pa-pb,draws)
    result.update(a3_top10_case_coverage=pa,clinical_top10_case_coverage=pb,
        frozen_threshold_transfer_is_separate=True,probabilities_ensembled=False)
    return result
