"""Development-only natural spline quantile curves and Gaussian mixed models."""
import os,json,time,traceback
from pathlib import Path
import numpy as np,pandas as pd
from patsy import dmatrix
from statsmodels.regression.quantile_regression import QuantReg
ROOT=Path(os.environ.get('S3_RUN_DIR','./s3_run'));OUT=ROOT/'outputs'
FIDS={'Hb':41,'TG':39,'AC':0}
def basis(day):
    return np.asarray(dmatrix('cr(t,knots=(84,140,196,252),lower_bound=0,upper_bound=315)-1',{'t':np.asarray(day,float)}))

def fit_mixed(x,z,y,group,maxiter=500):
    """Exact Gaussian EM using per-pregnancy sufficient statistics (random 1,time)."""
    g,n=np.unique(group,return_inverse=True);k=len(g);p=x.shape[1]
    xtx=x.T@x;xty=x.T@y;yty=y@y
    zz=np.stack([np.bincount(n,weights=z[:,i]*z[:,j],minlength=k) for i in range(2) for j in range(2)],1).reshape(k,2,2)
    zy=np.stack([np.bincount(n,weights=z[:,i]*y,minlength=k) for i in range(2)],1)
    zx=np.stack([np.bincount(n,weights=z[:,i]*x[:,j],minlength=k) for i in range(2) for j in range(p)],1).reshape(k,2,p)
    beta=np.linalg.lstsq(xtx,xty,rcond=None)[0];res=y-x@beta
    s=max(float(np.var(res)),1e-8);d=np.eye(2)*s*.1;converged=False
    for it in range(maxiter):
        v=np.linalg.inv(np.linalg.inv(d)[None,:,:]+zz/s)
        b=np.einsum('kij,kj->ki',v,(zy-np.einsum('kip,p->ki',zx,beta))/s)
        newbeta=np.linalg.lstsq(xtx,xty-np.einsum('kip,ki->p',zx,b),rcond=None)[0]
        second=v+b[:,:,None]*b[:,None,:]
        news=max(float((yty-2*newbeta@xty+newbeta@xtx@newbeta-2*np.sum(b*(zy-np.einsum('kip,p->ki',zx,newbeta)))+np.einsum('kij,kij->',zz,second))/len(y)),1e-8)
        newd=second.mean(0);eig,u=np.linalg.eigh(newd);newd=(u*np.maximum(eig,1e-8))@u.T
        change=max(np.max(np.abs(newbeta-beta)/(1+np.abs(beta))),abs(news-s)/(1+s),np.max(np.abs(newd-d)/(1+np.abs(d))))
        beta,s,d=newbeta,news,newd
        if change<1e-6:converged=True;break
    return {'beta':beta.tolist(),'D':d.tolist(),'sigma2':s,'iterations':it+1,'converged':converged,'method':'Gaussian_EM_random_intercept_and_day_over_280_slope'}

def main():
    start=time.time();pack=ROOT/'data/train_pack'
    cohort=pd.read_parquet(pack/'cohort_split.parquet');ids=set(cohort.loc[cohort.year.le(2021),'pregnancy_seq'])
    d=pd.read_parquet(pack/'dynamic.parquet');d=d[d.pregnancy_seq.isin(ids)&d.feature_index.isin(FIDS.values())]
    result={'training_years':[2019,2020,2021],'knots_days':[84,140,196,252],'natural_boundary_days':[0,315],'models':{}}
    for name,fid in FIDS.items():
        q=d[d.feature_index.eq(fid)].sort_values(['pregnancy_seq','measurement_ga_day']);x=basis(q.measurement_ga_day);y=q.value.to_numpy(float)
        quant={}
        for tau in [.1,.5,.9]:
            fit=QuantReg(y,x).fit(q=tau,max_iter=2000,p_tol=1e-6)
            quant[str(tau)]={'coef':fit.params.tolist(),'iterations':int(fit.iterations)}
        z=np.c_[np.ones(len(q)),q.measurement_ga_day.to_numpy()/280]
        mixed=fit_mixed(x,z,y,q.pregnancy_seq.to_numpy())
        result['models'][name]={'fid':fid,'observations':len(q),'quantiles':quant,'mixed':mixed}
        result['elapsed_seconds']=time.time()-start
        (OUT/'population_baselines.json').write_text(json.dumps(result,indent=2))
        print('BASELINE_FINISHED',name,len(q),flush=True)
    result['complete']=True;(OUT/'population_baselines.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':
    try:main()
    except Exception:
        (OUT/'baseline_error.txt').write_text(traceback.format_exc());raise
