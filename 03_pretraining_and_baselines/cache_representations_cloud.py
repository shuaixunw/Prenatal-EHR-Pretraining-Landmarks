import hashlib
import torch
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def history_batch(pop,ids,cut,capacity):
    counts=pop.history_counts(ids,cut);take=counts.clamp_max(292)
    start=pop.starts[ids]+(counts-292).clamp_min(0)
    rr=torch.arange(capacity-28,device='cuda');ix=(start[:,None]+rr[None,:]).clamp_max(len(pop.fid)-1)
    obs=rr[None,:]<take[:,None];known=pop.static_known[ids]&(pop.static_available[ids]<cut[:,None])
    b=len(ids);token=torch.zeros(b,capacity,device='cuda',dtype=torch.long);token[:,0]=1
    token[:,1:28]=torch.where(known,torch.arange(5,32,device='cuda')[None,:],4)
    token[:,28:]=torch.where(obs,pop.fid[ix]+32,0)
    value=torch.zeros(b,capacity,device='cuda');value[:,1:28]=torch.where(known,pop.static[ids],0);value[:,28:]=torch.where(obs,pop.value[ix],0)
    m=torch.zeros_like(value);a=torch.zeros_like(value);m[:,1:28]=torch.where(known,pop.static_available[ids],0);a[:,1:28]=m[:,1:28]
    m[:,28:]=torch.where(obs,pop.measurement[ix],0);a[:,28:]=torch.where(obs,pop.available[ix],0)
    valid=token.ne(0);dynamic=valid&(token>=32)
    assert (m[dynamic]<cut[:,None].expand_as(m)[dynamic]).all()
    assert (a[dynamic]<cut[:,None].expand_as(a)[dynamic]).all()
    return token,value,m,a,valid

def encode(model,b):
    token,value,m,a,valid=b
    x=model.token(token)+model.value(value[...,None])+model.time(torch.stack([m,a],-1)/280)
    for block in model.blocks:x=block(x,m,valid)
    x=model.norm(x);mask=valid&(token>=5)
    mean=(x*mask[...,None]).sum(1)/mask.sum(1).clamp_min(1)[...,None]
    return torch.cat([x[:,0],mean],-1)
