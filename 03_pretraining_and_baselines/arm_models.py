"""S4 objectives; same Large initialization as S3. No clinical file I/O."""
import torch
from torch import nn
from torch.nn import functional as F
from a3_model import EngineeringA3

class GRUForecast(nn.Module):
    def __init__(self):
        super().__init__();self.token=nn.Embedding(84,512,padding_idx=0);self.value=nn.Linear(1,512);self.time=nn.Linear(2,512);self.query_day=nn.Linear(1,512)
        self.encoder=nn.GRU(512,256,2,batch_first=True,dropout=.1);self.decoder=nn.GRU(512,256,2,batch_first=True,dropout=.1)
        self.quantile=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,256),nn.GELU(),nn.Linear(256,3))
    def forward(self,token,value,measure,available,valid,qfid,qday):
        x=self.token(token)+self.value(value[...,None])+self.time(torch.stack([measure,available],-1)/280)
        packed=nn.utils.rnn.pack_padded_sequence(x,valid.sum(1).cpu(),batch_first=True,enforce_sorted=False)
        _,h=self.encoder(packed);q=self.token(qfid+32)+self.query_day(qday[...,None]/280);y,_=self.decoder(q,h);raw=self.quantile(y)
        med=raw[...,0];return torch.stack([med-F.softplus(raw[...,1]),med,med+F.softplus(raw[...,2])],-1),h[-1]

class ArmModel(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm;self.net=GRUForecast() if arm=='GRU' else EngineeringA3()
    def forward(self,b):
        # Component order: trajectory/reconstruction/category/terminalGA/gap.
        sums=[b['value'].sum()*0 for _ in range(5)];counts=[b['value'].new_tensor(0.) for _ in range(5)]
        if self.arm in ['A3','A3+','GRU']:
            pred,_=self.net(b['token'],b['value'],b['measurement'],b['available'],b['valid'],b['qfid'],b['qday'])
            err=b['target'][...,None]-pred.float();tau=pred.new_tensor([.1,.5,.9],dtype=torch.float32)
            sums[0]=(torch.maximum(tau*err,(tau-1)*err)*b['qvalid'][...,None]).sum();counts[0]=3*b['qvalid'].sum()
        else:
            n=self.net;t=b['corrupt_token'] if self.arm in ['A1','A2'] else b['token'];v=b['corrupt_value'] if self.arm in ['A1','A2'] else b['value']
            x=n.token(t)+n.value(v[...,None])+n.time(torch.stack([b['measurement'],b['available']],-1)/280)
            for block in n.blocks:x=block(x,b['measurement'],b['valid'])
            x=n.norm(x)
            if self.arm in ['A1','A2']:
                mask=b['masked'];r=n.recon(x).squeeze(-1).float();logits=n.category(x)[...,32:].float()
                sums[1]=((r-b['value'])**2*mask).sum();counts[1]=mask.sum()
                ce=F.cross_entropy(logits.flatten(0,1),(b['token']-32).clamp(0,51).flatten(),reduction='none').reshape_as(mask)
                sums[2]=(ce*mask).sum();counts[2]=mask.sum()
                if self.arm=='A2':
                    ga=n.delivery_ga(x[:,0]).flatten().float();sums[3]=((ga-b['ga_target'])**2*b['ga_valid']).sum();counts[3]=b['ga_valid'].sum()
            elif self.arm=='A4':
                h=x[:,0];ok=b['next_valid'];r=n.recon(h).flatten().float();logits=n.category(h)[:,32:].float();gap=n.next_gap(h).flatten().float()
                sums[1]=((r-b['next_value'])**2*ok).sum();counts[1]=ok.sum()
                sums[2]=(F.cross_entropy(logits,b['next_fid'],reduction='none')*ok).sum();counts[2]=ok.sum()
                sums[4]=((gap-b['next_log_gap'])**2*ok).sum();counts[4]=ok.sum()
        numer=torch.stack(sums);denom=torch.stack([c.to(numer.device) for c in counts]);loss=(numer/denom.clamp_min(1)).sum()
        return loss,numer,denom

def add_targets(pop,b,g,arm,pool=None,ga=None):
    if arm in ['A1','A2']:
        dynamic=b['valid']&(b['token']>=32);u=torch.rand(b['token'].shape,device=pop.device,generator=g);mask=dynamic&(u<.15)
        replace=torch.rand(u.shape,device=pop.device,generator=g);t=b['token'].clone();v=b['value'].clone()
        to_mask=mask&(replace<.8);t[to_mask]=2;v[to_mask]=0
        # Random replacements draw pairs from development-only measurements.
        draw=torch.randint(0,len(pool[0]),t.shape,device=pop.device,generator=g);to_rand=mask&(replace>=.8)&(replace<.9)
        t=torch.where(to_rand,pool[0][draw]+32,t);v=torch.where(to_rand,pool[1][draw],v)
        b.update(corrupt_token=t,corrupt_value=v,masked=mask)
        if arm=='A2':b['ga_target']=ga[0][b['pregnancy_index']];b['ga_valid']=ga[1][b['pregnancy_index']]
    elif arm=='A4':
        idx,valid=pop.dense(b['pregnancy_index']);future=valid&(pop.available[idx]>b['cutoff'][:,None]);ok=future.any(1)
        rank=torch.where(future,pop.available[idx],torch.inf).argmin(1);rr=torch.arange(len(rank),device=pop.device);ix=idx[rr,rank]
        b.update(next_valid=ok,next_fid=pop.fid[ix],next_value=torch.where(ok,pop.value[ix],0),next_log_gap=torch.where(ok,torch.log1p((pop.available[ix]-b['cutoff']).clamp_min(0)),0))
    return b
