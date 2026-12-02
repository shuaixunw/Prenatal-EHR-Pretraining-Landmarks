"""Mechanical prospective H5/original route, only when all paired fits exist.

Returns pending rather than estimating incomplete seeds/draws. Patient-level
arrays remain local. Original19 family is separate and unchanged.
"""
from pathlib import Path
import json,time
import numpy as np,pandas as pd
from paired_statistics import RankedAUC,h5,route
S=Path(__file__).resolve().parents[1]

def build():
    c=pd.read_parquet(S/'local/cohort_partition.parquet');mothers=c.mother_seq.to_numpy();all_m=[];entries={};missing=[]
    for w in [14,20,24,28]:
        entries[w]={}
        for ep in ['SGA','LGA']:
            r=np.load(S/f'local/risk_{ep}_L{w}.npz');y=r['y'];cal=r['risk']&c.partition.eq('val_cal').to_numpy();all_m.extend(mothers[cal]);entries[w][ep]={'y':y,'A3':[],'Summary-LR':[]}
            for arm in ['A3','Summary-LR']:
                for pre in ([1101,2202,3303] if arm=='A3' else [None]):
                    for draw in [4101,4102,4103,4104,4105]:
                        if arm=='A3':key=f'A3_{pre}_L{w}_{ep}_f0.1_s{draw}';p=S/'local/probe_predictions'/f'{key}.npz';meta=S/'outputs/probe_jobs'/f'{key}.json'
                        else:key=f'Summary-LR_{ep}_L{w}_f0.1_s{draw}';p=S/'local/classical_predictions'/f'{key}.npz';meta=S/'outputs/classical_jobs'/f'{key}.json'
                        if not p.exists() or not meta.exists():missing.append(key);continue
                        assert json.loads(meta.read_text())['status']=='COMPLETE'
                        d=np.load(p);rows=d['val_cal_rows'];assert np.array_equal(rows,np.flatnonzero(cal))
                        entries[w][ep][arm].append((rows,d['prediction']))
    if missing:return None,{'status':'PENDING','missing_fit_count':len(missing),'missing_fits':missing,'H5_calculated':False}
    union=np.unique(all_m);groups={}
    for w in entries:
        groups[w]={}
        for ep,e in entries[w].items():
            groups[w][ep]={a:[RankedAUC(e['y'][rows],pred,np.searchsorted(union,mothers[rows])) for rows,pred in e[a]] for a in ['A3','Summary-LR']}
    result=h5(groups,len(union));boot=result.pop('bootstrap_slopes');np.save(S/'local/H5_bootstrap_slopes.npy',boot)
    result.update(status='COMPLETE',scope='2022 val_cal,10%,secondary preregistered within nc_stages protocol; legacy L24 exposure disclosed',mother_universe_n=len(union),years_used=[2022],S4b_execution_authorized=False)
    return result,None

def original():
    c=pd.read_parquet(S/'local/cohort_partition.parquet');mothers=c.mother_seq.to_numpy();entries={};missing=[];all_m=[]
    for ep in ['GDM','SGA','LGA']:
        r=np.load(S/f'local/risk_{ep}_L14.npz');y=r['y'];cal=r['risk']&c.partition.eq('val_cal').to_numpy();all_m.extend(mothers[cal]);entries[ep]={'y':y}
        for arm in ['A3','A1','A4','Summary-LR']:
            entries[ep][arm]=[]
            for pre in ([None] if arm=='Summary-LR' else [1101,2202,3303]):
                for draw in [4101,4102,4103,4104,4105]:
                    if pre is None:key=f'Summary-LR_{ep}_L14_f0.1_s{draw}';p=S/'local/classical_predictions'/f'{key}.npz'
                    else:key=f'{arm}_{pre}_L14_{ep}_f0.1_s{draw}';p=S/'local/probe_predictions'/f'{key}.npz'
                    if not p.exists():missing.append(key);continue
                    d=np.load(p);rows=d['val_cal_rows'];assert np.array_equal(rows,np.flatnonzero(cal));entries[ep][arm].append((rows,d['prediction']))
    if missing:return None,{'status':'PENDING','missing_fit_count':len(missing),'missing_fits':missing,'original_route_calculated':False}
    union=np.unique(all_m);groups={}
    for ep,e in entries.items():groups[ep]={a:[RankedAUC(e['y'][rows],pred,np.searchsorted(union,mothers[rows])) for rows,pred in e[a]] for a in ['A3','A1','A4','Summary-LR']}
    def estimate(w):
        return {ep:{a:float(np.mean([f(w) for f in z['A3']])-np.mean([f(w) for f in z[a]])) for a in ['A1','A4','Summary-LR']} for ep,z in groups.items()}
    point=estimate(np.ones(len(union),dtype=np.int32));values={ep:{a:[] for a in z} for ep,z in point.items()};rng=np.random.default_rng(6203)
    for _ in range(2000):
        w=np.bincount(rng.integers(0,len(union),len(union)),minlength=len(union));z=estimate(w)
        for ep in z:
            for a in z[ep]:values[ep][a].append(z[ep][a])
    output={}
    for ep,z in point.items():
        output[ep]={}
        for a,d in z.items():
            b=np.asarray(values[ep][a]);valid=b[np.isfinite(b)];ci=np.quantile(valid,[.025,.975])
            output[ep][a]={'delta_AUROC':d,'lower_CI95':float(ci[0]),'upper_CI95':float(ci[1]),'bootstrap_valid':len(valid),'bootstrap_invalid':2000-len(valid)}
    return output,None

def main():
    hp=S/'outputs/H5_validation_result.json';op=S/'outputs/original_route_comparisons.json'
    h=json.loads(hp.read_text()) if hp.exists() else None
    if h is None:
        h,pending=build()
        if h is None:(S/'outputs/H5_pending.json').write_text(json.dumps(pending,indent=2))
        else:
            with hp.open('x') as f:json.dump(h,f,indent=2)
    o=json.loads(op.read_text()) if op.exists() else None
    if o is None:
        o,pending=original()
        if o is None:(S/'outputs/original_route_pending.json').write_text(json.dumps(pending,indent=2))
        else:
            with op.open('x') as f:json.dump(o,f,indent=2)
    if h is not None and o is not None:
        result=route(o,h);out=S/'outputs/S4b_route_decision.json'
        if not out.exists():
            with out.open('x') as f:json.dump(result,f,indent=2)
        print(json.dumps(result))
    else:print('ROUTE_PENDING_COMPLETE_PAIRED_FITS_NO_PARTIAL_DECISION')

if __name__=='__main__':main()
