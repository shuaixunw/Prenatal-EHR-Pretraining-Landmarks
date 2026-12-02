import numpy as np
import pandas as pd
import torch
from cache_representations_cloud import history_batch, encode
def draw(m,y,f,seed):
    if f==1:return np.ones(len(y),bool)
    g=pd.DataFrame({'mother':m,'y':y}).groupby('mother',sort=True).y.max();rng=np.random.default_rng(seed);chosen=[]
    for cls in [0,1]:
        ids=g.index[g.eq(cls)].to_numpy();rng.shuffle(ids);chosen.extend(ids[:int(np.floor(len(ids)*f+.5))])
    return np.isin(m,chosen)

def batches(pop,rows,shuffle,g):
    ids=torch.as_tensor(rows,dtype=torch.long,device='cuda')
    if shuffle:ids=ids[torch.randperm(len(ids),device='cuda',generator=g)]
    for ix in ids.split(64):
        cut=torch.full((len(ix),),98.,device='cuda');count=pop.history_counts(ix,cut)
        needed=int((count.clamp_max(292)+28).max());cap=next(c for c in [64,128,192,256,320] if c>=needed)
        yield ix,history_batch(pop,ix,cut,cap)

def inference(pop,m,head,rows):
    pred=[];m.eval();head.eval()
    with torch.inference_mode():
        for ix,b in batches(pop,rows,False,None):pred.append(torch.sigmoid(head(encode(m,b))).flatten().cpu().numpy())
    return np.concatenate(pred)
