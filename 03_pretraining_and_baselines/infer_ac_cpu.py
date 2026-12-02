"""Frozen epoch30 CPU FP32 inference only; no gradients or model training."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from common import *
import torch,time
from a3_model import EngineeringA3

def main():
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    ck=OLD/'checkpoints/epoch_30.pt'
    assert sha(ck)=='f7e47ba8d343af2e9d205f518cd2010164f2afe241e08a52a1f162dbce8d2b0a'
    m=EngineeringA3().cpu().eval();state=torch.load(ck,map_location='cpu',weights_only=False);m.load_state_dict(state['model']);del state
    c=cohort();c=c[c.year.eq(2022)].reset_index(drop=True)
    h=history();h=h[h.pregnancy_seq.isin(c.pregnancy_seq)].sort_values(['pregnancy_seq','available_ga_day','feature_index'],kind='stable')
    groups={k:g.tail(292) for k,g in h.groupby('pregnancy_seq',sort=False)}
    s=pd.read_parquet(PACK/'static.parquet');s=s[s.pregnancy_seq.isin(c.pregnancy_seq)&s.available_ga_day.lt(98)&np.isfinite(s.normalized_value)]
    sg={k:g for k,g in s.groupby('pregnancy_seq',sort=False)}
    standard=json.loads((PACK/'standardization.json').read_text())['dynamic'];scale=next(x for x in standard if x['feature_index']==0)
    result=[];started=time.time()
    with torch.inference_mode():
        for start in range(0,len(c),32):
            sub=c.iloc[start:start+32];cap=next(x for x in [64,128,192,256,320] if x>=28+max((len(groups.get(pid,[])) for pid in sub.pregnancy_seq),default=0));b=len(sub)
            tok=torch.zeros((b,cap),dtype=torch.long);tok[:,0]=1;tok[:,1:28]=4
            val=torch.zeros((b,cap));meas=torch.zeros_like(val);avail=torch.zeros_like(val)
            for j,pid in enumerate(sub.pregnancy_seq):
                st=sg.get(pid)
                if st is not None:
                    ix=torch.tensor(st.feature_index.to_numpy(),dtype=torch.long);tok[j,ix+1]=ix+5;val[j,ix+1]=torch.tensor(st.normalized_value.to_numpy(),dtype=torch.float32);meas[j,ix+1]=torch.tensor(st.available_ga_day.to_numpy(),dtype=torch.float32);avail[j,ix+1]=meas[j,ix+1]
                g=groups.get(pid)
                if g is not None:
                    sl=slice(28,28+len(g));tok[j,sl]=torch.tensor(g.feature_index.to_numpy()+32);val[j,sl]=torch.tensor(g.normalized_value.to_numpy(),dtype=torch.float32);meas[j,sl]=torch.tensor(g.measurement_ga_day.to_numpy(),dtype=torch.float32);avail[j,sl]=torch.tensor(g.available_ga_day.to_numpy(),dtype=torch.float32)
            valid=tok.ne(0);qfid=torch.zeros((b,16),dtype=torch.long);qday=torch.tensor([196.]*8+[252.]*8).expand(b,-1)
            pred,_=m(tok,val,meas,avail,valid,qfid,qday);out=pred[:,[0,8],1].numpy()*scale['sd']+scale['mean']
            for j,pid in enumerate(sub.pregnancy_seq):result.append({'pregnancy_seq':pid,'ac_pred28':out[j,0],'ac_pred36':out[j,1]})
            write('ac_cpu_inference_progress.json',{'completed':min(start+32,len(c)),'total':len(c),'elapsed_seconds':time.time()-started,'device':'cpu','neural_training':False})
    pd.DataFrame(result).to_parquet(R/'local/ac_cpu_predictions.parquet',compression='zstd',index=False)
    write('ac_cpu_inference.json',{'n':len(c),'seconds':time.time()-started,'device':'cpu','dtype':'float32','frozen_checkpoint_sha256':sha(ck),'no_training':True,'query_equivalence':'independent cross-attention queries; eight identical queries each at28/36, use first of each; evaluation dropout0','original_inference_dtype':'GPU BF16; CPU numerical differences must be reported'})
    print('FROZEN_AC_CPU_INFERENCE_DONE',len(c),flush=True)
if __name__=='__main__':main()
