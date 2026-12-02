"""Mother-cluster inference on means of individual fitted-model metrics.

No file I/O. H5 uses a single shared mother-resampling universe at all times.
"""
import numpy as np

def slope(weeks,delta):
    x=np.asarray(weeks,dtype=float);x=x-x.mean()
    return np.sum(np.asarray(delta,dtype=float)*x,axis=-1)/np.dot(x,x)

class RankedAUC:
    def __init__(self,y,p,mother_index):
        y=np.asarray(y,dtype=float);p=np.asarray(p,dtype=float)
        assert len(y)==len(p)==len(mother_index) and np.isfinite(p).all()
        assert set(np.unique(y)).issubset({0,1})
        order=np.argsort(p,kind='stable');self.y=y[order];self.mi=np.asarray(mother_index)[order]
        self.starts=np.r_[0,np.flatnonzero(np.diff(p[order])!=0)+1]
    def __call__(self,mother_multiplicity):
        w=np.asarray(mother_multiplicity)[self.mi]
        pos=np.add.reduceat(w*self.y,self.starts);neg=np.add.reduceat(w*(1-self.y),self.starts)
        den=pos.sum()*neg.sum()
        if den==0:return np.nan
        return np.sum(pos*(np.cumsum(neg)-.5*neg))/den

def h5(auc_by_week,universe_n,replicates=2000,seed=6203):
    """auc_by_week[w][endpoint][model] -> list of RankedAUC, 15 or5.

    Five Summary-LR estimators and fifteen A3 estimators yield exactly the
    approved mean AUROCs; repeating each LR three times gives the same mean.
    """
    weeks=[14,20,24,28]
    def estimate(multiplicity):
        ds=[];sep={'SGA':[],'LGA':[]}
        for w in weeks:
            for ep in ['SGA','LGA']:
                z=auc_by_week[w][ep]
                a=np.asarray([f(multiplicity) for f in z['A3']]);b=np.asarray([f(multiplicity) for f in z['Summary-LR']])
                # An undefined fitted-model metric invalidates the replicate,
                # rather than silently changing its model/draw composition.
                diff=a.mean()-b.mean();sep[ep].append(diff)
            ds.append(.5*(sep['SGA'][-1]+sep['LGA'][-1]))
        return float(slope(weeks,ds)),ds,{e:float(slope(weeks,v)) for e,v in sep.items()}
    ones=np.ones(universe_n,dtype=np.int32)
    point,deltas,separate=estimate(ones);rng=np.random.default_rng(seed);values=[];invalid=0
    endpoint_deltas={e:{w:float(np.mean([f(ones) for f in auc_by_week[w][e]['A3']])-np.mean([f(ones) for f in auc_by_week[w][e]['Summary-LR']])) for w in weeks} for e in ['SGA','LGA']}
    endpoint_boot={e:[] for e in ['SGA','LGA']}
    for _ in range(replicates):
        multiplicity=np.bincount(rng.integers(0,universe_n,universe_n),minlength=universe_n)
        s,_,endpoint_slopes=estimate(multiplicity)
        if np.isfinite(s):
            values.append(s)
            for e in endpoint_boot:endpoint_boot[e].append(endpoint_slopes[e])
        else:invalid+=1
    ci=np.quantile(values,[.025,.975]).tolist() if values else [None,None]
    return {'point_slope_per_week':point,'delta_by_week':dict(zip(weeks,deltas)),'CI95_percentile':ci,'bootstrap_replicates_requested':replicates,'valid_replicates':len(values),'invalid_replicates':invalid,'separate_endpoint_slopes':separate,'separate_endpoint_delta_by_week':endpoint_deltas,'separate_endpoint_slope_CI95':{e:np.quantile(v,[.025,.975]).tolist() if v else [None,None] for e,v in endpoint_boot.items()},'endpoint_slope_signs_opposite':separate['SGA']*separate['LGA']<0,'pass':bool(np.isfinite(point) and ci[0] is not None and point>0 and ci[0]>0),'bootstrap_slopes':np.asarray(values)}

def paired_p_value(bootstrap_differences,observed):
    b=np.asarray(bootstrap_differences);b=b[np.isfinite(b)]
    if not len(b):return np.nan
    return (np.sum(np.abs(b-observed)>=abs(observed))+1)/(len(b)+1)

def route(original_endpoint_comparisons,h5_result):
    passes={ep:all(v['delta_AUROC']>=.02 and v['lower_CI95']>0 for v in comps.values()) and set(comps)=={'A1','A4','Summary-LR'} for ep,comps in original_endpoint_comparisons.items()}
    original=sum(passes.get(e,False) for e in ['GDM','SGA','LGA'])>=2
    added=bool(h5_result['pass'])
    return {'original_endpoint_pass':passes,'original_rule_pass':original,'H5_rule_pass':added,'recommend_S4b':original or added,'execution_requires_investigator_approval':True}
