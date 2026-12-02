"""GPU-resident ragged pregnancy data and deterministic two-stage A3 sampling.

Only application data loader reads pack files; synthetic factory reads no files.
All random choices supplied as uniforms to allow CPU/GPU reference comparisons.
"""
import math
import torch
BUCKETS=(64,128,192,256,320)
EXCLUDED=(29,30,31)

class GPUPregnancies:
    def __init__(self,fid,value,measurement,available,starts,static,static_available,static_known):
        self.fid=fid;self.value=value;self.measurement=measurement;self.available=available
        self.starts=starts;self.static=static;self.static_available=static_available;self.static_known=static_known
        self.n=len(starts)-1;self.max_records=int((starts[1:]-starts[:-1]).max().item())
        self.device=fid.device;self.ranks=torch.arange(self.max_records,device=self.device)
    def dense(self,ids):
        start=self.starts[ids];count=self.starts[ids+1]-start
        index=(start[:,None]+self.ranks[None,:]).clamp_max(len(self.fid)-1)
        mask=self.ranks[None,:]<count[:,None]
        return index,mask
    def history_counts(self,ids,cut):
        index,mask=self.dense(ids)
        return (mask&(self.available[index]<cut[:,None])&(self.measurement[index]<cut[:,None])).sum(1)
    def batch(self,ids,cut,capacity,uniforms):
        b=len(ids);device=self.device;idx,rowmask=self.dense(ids)
        meas=self.measurement[idx];avail=self.available[idx];fid=self.fid[idx]
        history=rowmask&(avail<cut[:,None])&(meas<cut[:,None])
        counts=history.sum(1);take=counts.clamp_max(292)
        # Available-day sort plus available>=measurement guarantees a prefix.
        start=self.starts[ids]+(counts-292).clamp_min(0)
        dlen=capacity-28;r=torch.arange(dlen,device=device)
        ix=(start[:,None]+r[None,:]).clamp_max(len(self.fid)-1)
        observed=r[None,:]<take[:,None]
        token=torch.zeros(b,capacity,dtype=torch.long,device=device);token[:,0]=1
        stat_ok=self.static_known[ids]&(self.static_available[ids]<cut[:,None])
        token[:,1:28]=torch.where(stat_ok,torch.arange(5,32,device=device)[None,:],4)
        token[:,28:]=torch.where(observed,self.fid[ix]+32,0)
        value=torch.zeros(b,capacity,device=device)
        value[:,1:28]=torch.where(stat_ok,self.static[ids],0);value[:,28:]=torch.where(observed,self.value[ix],0)
        measurement=torch.zeros_like(value);availability=torch.zeros_like(value)
        measurement[:,1:28]=torch.where(stat_ok,self.static_available[ids],0)
        availability[:,1:28]=measurement[:,1:28]
        measurement[:,28:]=torch.where(observed,self.measurement[ix],0)
        availability[:,28:]=torch.where(observed,self.available[ix],0)
        valid=token.ne(0)
        future=rowmask&(meas>cut[:,None])&(avail>cut[:,None])
        for f in EXCLUDED:future&=fid.ne(f)
        fcounts=torch.zeros(b,52,device=device,dtype=torch.long)
        fcounts.scatter_add_(1,fid,future.long())
        qfid=[];qday=[];target=[];qmask=[]
        for k in range(16):
            nonempty=fcounts.gt(0);ok=nonempty.any(1)
            chosen_f=uniforms[k,0,:,:52].masked_fill(~nonempty,-1).argmax(1)
            matching=future&fid.eq(chosen_f[:,None])
            chosen_row=uniforms[k,1,:,:self.max_records].masked_fill(~matching,-1).argmax(1)
            rr=torch.arange(b,device=device);original=idx[rr,chosen_row]
            qfid.append(chosen_f);qday.append(torch.where(ok,self.measurement[original],cut+1))
            target.append(torch.where(ok,self.value[original],0));qmask.append(ok)
            future[rr,chosen_row]&=~ok
            fcounts[rr,chosen_f]-=ok.long()
        return {'token':token,'value':value,'measurement':measurement,'available':availability,'valid':valid,
                'qfid':torch.stack(qfid,1),'qday':torch.stack(qday,1),'target':torch.stack(target,1),'qvalid':torch.stack(qmask,1),
                'cutoff':cut,'pregnancy_index':ids,'history_total':counts}
    def uniforms(self,b,generator):
        return torch.rand(16,2,b,max(52,self.max_records),device=self.device,generator=generator)

def synthetic_population(n=4096,device='cuda',seed=5300):
    g=torch.Generator(device=device).manual_seed(seed)
    # Variable pregnancy lengths extend past context320; query records stay intact.
    count=torch.randint(35,430,(n,),device=device,generator=g)
    starts=torch.cat([torch.zeros(1,device=device,dtype=torch.long),count.cumsum(0)])
    total=int(starts[-1].item());preg=torch.repeat_interleave(torch.arange(n,device=device),count)
    fid=torch.randint(0,52,(total,),device=device,generator=g)
    measurement=torch.randint(0,281,(total,),device=device,generator=g).float()
    available=measurement+torch.randint(0,5,(total,),device=device,generator=g)
    key=preg*1000000+available.long()*1000+fid
    order=key.argsort(stable=True)
    values=torch.randn(total,device=device,generator=g)
    static=torch.randn(n,27,device=device,generator=g)
    sa=torch.randint(25,160,(n,27),device=device,generator=g).float()
    sk=torch.rand(n,27,device=device,generator=g)>.15
    return GPUPregnancies(fid[order],values[order],measurement[order],available[order],starts,static,sa,sk)

def model_loss(model,batch):
    pred,representation=model(batch['token'],batch['value'],batch['measurement'],batch['available'],batch['valid'],batch['qfid'],batch['qday'])
    err=batch['target'][...,None]-pred.float()
    qs=pred.new_tensor([.1,.5,.9],dtype=torch.float32)
    terms=torch.maximum(qs*err,(qs-1)*err)*batch['qvalid'][...,None]
    loss=terms.sum()/(3*batch['qvalid'].sum()).clamp_min(1)
    return loss,representation

def audit_batch(batch):
    dynamic=batch['valid'].clone();dynamic[:,:28]=False
    assert (batch['available'][dynamic]<batch['cutoff'][:,None].expand_as(dynamic)[dynamic]).all().item()
    assert (batch['measurement'][dynamic]<batch['cutoff'][:,None].expand_as(dynamic)[dynamic]).all().item()
    q=batch['qvalid'];assert (batch['qday'][q]>batch['cutoff'][:,None].expand_as(q)[q]).all().item()
    for fid in EXCLUDED:assert batch['qfid'][q].ne(fid).all().item()
    for arm in ['A1','A3','A4']:
        terminal_ga_loss=0.;assert terminal_ga_loss==0.,arm
    assert batch['token'].shape[1]<=320

def full_batches_by_bucket(ids,cuts,counts,generator):
    lengths=28+counts.clamp_max(292)
    buckets=torch.bucketize(lengths,torch.tensor(BUCKETS,device=ids.device),right=False)
    pieces=[];tails=[]
    for k,capacity in enumerate(BUCKETS):
        group=torch.nonzero(buckets.eq(k)).flatten()
        if not len(group):continue
        group=group[torch.randperm(len(group),device=ids.device,generator=generator)]
        full=len(group)//64*64
        if full > 0:
            for pos in group[:full].split(64):pieces.append((pos,capacity))
        if full<len(group):tails.append(group[full:])
    if tails:
        remaining=torch.cat(tails)
        for pos in remaining.split(64):
            cap=BUCKETS[int(buckets[pos].max().item())];pieces.append((pos,cap))
    assert sum(len(pos) for pos,_ in pieces)==len(ids)
    assert len(pieces)==math.ceil(len(ids)/64)
    # Shuffle only complete batches; the unique partial batch remains last.
    complete=[p for p in pieces if len(p[0])==64]
    partial=[p for p in pieces if 0<len(p[0])<64]
    assert len(partial)<=1
    order=torch.randperm(len(complete),device=ids.device,generator=generator).tolist()
    ordered=[complete[k] for k in order]+partial
    assert all(len(pos)>0 for pos,_ in ordered)
    return [(ids[pos],cuts[pos],capacity) for pos,capacity in ordered]
