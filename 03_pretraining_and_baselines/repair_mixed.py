"""Repair Gaussian spline/random intercept-slope ML via profiled likelihood.

Same fixed/random effects as original EM; fit development years only. No A3 fit.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
from common import *
import time
from scipy.optimize import minimize
from population_baselines import basis,FIDS

def stats(q):
    day=q.measurement_ga_day.to_numpy(float);raw=q.value.to_numpy(float)
    location=float(raw.mean());scale=float(raw.std());y=(raw-location)/scale
    x=basis(day);z=np.c_[np.ones(len(q)),day/280];_,g=np.unique(q.pregnancy_seq.to_numpy(),return_inverse=True);k=g.max()+1;p=x.shape[1]
    zz=np.stack([np.bincount(g,weights=z[:,i]*z[:,j],minlength=k) for i in range(2) for j in range(2)],1).reshape(k,2,2)
    zx=np.stack([np.bincount(g,weights=z[:,i]*x[:,j],minlength=k) for i in range(2) for j in range(p)],1).reshape(k,2,p)
    zy=np.stack([np.bincount(g,weights=z[:,i]*y,minlength=k) for i in range(2)],1)
    return {'N':len(q),'k':k,'p':p,'zz':zz,'zx':zx,'zy':zy,'xtx':x.T@x,'xty':x.T@y,'yty':y@y,'location':location,'scale':scale}

def evaluate(v,a,detail=False):
    sd=np.exp(v[:2]);rho=np.tanh(v[2]);D=np.array([[sd[0]**2,rho*sd[0]*sd[1]],[rho*sd[0]*sd[1],sd[1]**2]]);s=float(np.exp(v[3]))
    inv=np.linalg.inv(D);M=inv[None,:,:]+a['zz']/s;W=np.linalg.inv(M)
    xx=a['xtx']/s-np.einsum('kip,kij,kjq->pq',a['zx'],W,a['zx'])/s**2
    xy=a['xty']/s-np.einsum('kip,kij,kj->p',a['zx'],W,a['zy'])/s**2
    beta=np.linalg.solve(xx,xy)
    quad=a['yty']/s-np.einsum('ki,kij,kj->',a['zy'],W,a['zy'])/s**2-beta@xy
    logdet=a['N']*np.log(s)+a['k']*np.linalg.slogdet(D)[1]+np.linalg.slogdet(M)[1].sum()
    nll=.5*(logdet+quad+a['N']*np.log(2*np.pi))/a['N']
    if detail:
        return {'beta':(beta*a['scale']+a['location']).tolist(),'D':(D*a['scale']**2).tolist(),'sigma2':s*a['scale']**2,'nll_per_observation_standardized':float(nll)}
    return nll

def fit(q,old):
    a=stats(q);D=np.asarray(old['D'])/a['scale']**2;s=old['sigma2']/a['scale']**2;sd=np.sqrt(np.diag(D));rho=np.clip(D[0,1]/np.prod(sd),-.999,.999)
    initial=np.r_[np.log(sd),np.arctanh(rho),np.log(s)]
    starts=[initial,np.array([-.7,-.7,0.,-.7]),np.array([-.2,.2,-.5,-1.])]
    attempts=[];fits=[]
    for i,v in enumerate(starts):
        t=time.time();res=minimize(evaluate,v,args=(a,),method='L-BFGS-B',bounds=[(-9,4),(-9,4),(-5,5),(-14,5)],options={'maxiter':2000,'ftol':1e-12,'gtol':1e-6,'maxls':40})
        attempts.append({'start':i,'success':bool(res.success),'message':str(res.message),'iterations':int(res.nit),'nll_per_observation':float(res.fun),'gradient_max':float(np.max(np.abs(res.jac))),'parameters':res.x.tolist(),'seconds':time.time()-t});fits.append(res)
    ok=[v for v in fits if v.success and np.isfinite(v.fun)]
    if not ok:raise RuntimeError('No converged mixed likelihood optimization; preserve results and report')
    best=min(ok,key=lambda v:v.fun);result=evaluate(best.x,a,True)
    result.update({'converged':True,'method':'Gaussian_ML_profile_fixed_effects_LBFGSB_random_intercept_and_day_over280_slope','attempts':attempts,'initial_EM_nll_per_observation':float(evaluate(initial,a)),'observations':len(q),'training_pregnancies':int(q.pregnancy_seq.nunique()),'fit_years':[2019,2020,2021],'response_scale':'raw; internal affine standardization only, transformed back exactly','likelihood_improved_over_EM':bool(best.fun<=evaluate(initial,a)+1e-8)})
    assert result['likelihood_improved_over_EM']
    return result

def predict(q,history,model,nominal):
    beta=np.asarray(model['beta']);D=np.asarray(model['D']);s=model['sigma2'];hist={pid:g for pid,g in history.groupby('pregnancy_seq',sort=False)}
    days=np.unique(history.measurement_ga_day.to_numpy(float));design=basis(days) if len(days) else np.empty((0,len(beta)));fixed=basis([nominal])[0];out=[];fallback=0
    for pid in q.pregnancy_seq:
        g=hist.get(pid)
        if g is None or len(g)==0:b=np.zeros(2);fallback+=1
        else:
            z=np.c_[np.ones(len(g)),g.measurement_ga_day.to_numpy()/280];x=design[np.searchsorted(days,g.measurement_ga_day)]
            b=np.linalg.solve(np.linalg.inv(D)+z.T@z/s,z.T@(g.value.to_numpy()-x@beta)/s)
        out.append(fixed@beta+np.array([1,nominal/280])@b)
    return np.asarray(out),fallback

def main():
    c=cohort();dev=set(c.loc[c.year.le(2021),'pregnancy_seq']);val=set(c.loc[c.year.eq(2022),'pregnancy_seq'])
    d=pd.read_parquet(PACK/'dynamic.parquet');d=d[d.feature_index.isin(FIDS.values())].copy()
    old=json.loads((OLD/'outputs/population_baselines.json').read_text());original=json.loads((OLD/'outputs/trajectory_validation.json').read_text())['results']
    results=[];models={};started=time.time()
    for name,fid in FIDS.items():
        dd=d[d.feature_index.eq(fid)]
        if name in ['TG','AC']:
            q=dd[dd.pregnancy_seq.isin(dev)].sort_values(['pregnancy_seq','measurement_ga_day']);model=fit(q,old['models'][name]['mixed']);models[name]=model
            write('mixed_repaired_models.json',{'models':models,'elapsed_seconds':time.time()-started})
        else:model=old['models'][name]['mixed']
        v=dd[dd.pregnancy_seq.isin(val)];hist=v[v.measurement_ga_day.lt(98)&v.available_ga_day.lt(98)]
        for week in [28,36]:
            q=targets(v,fid,week);pred,fallback=predict(q,hist,model,week*7)
            previous=next(x for x in original if x['indicator']==name and x['week']==week);assert len(q)==previous['n']
            results.append({'indicator':name,'week':week,'n':len(q),'mixed_repaired_MAE':float(np.abs(q.value.to_numpy()-pred).mean()),'mixed_previous_MAE':previous['MAE']['mixed_effects'],'A3_MAE':previous['MAE']['A3'],'population_MAE':previous['MAE']['population'],'last_value_MAE':previous['MAE']['last_value'],'no_L14_history_n':fallback,'mixed_model_converged':model['converged'],'same_target_set_as_S3':True})
        write('trajectory_comparators.json',{'results':results,'elapsed_seconds':time.time()-started,'fit_years':[2019,2020,2021],'evaluation_year':2022,'A3_and_last_value_values':'unchanged S3 aggregates; no new A3 training','repair_scope':'TG and AC Gaussian ML optimizer only; no log transform needed'})
        print('MIXED_REPAIR_EVALUATED',name,flush=True)
if __name__=='__main__':main()
