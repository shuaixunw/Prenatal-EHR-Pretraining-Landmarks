"""Development-only full64 batches, carry tail across shuffled traversals."""
import torch
from real_pipeline import mother_order
from gpu_pipeline import full_batches_by_bucket,BUCKETS

def build_stream(pop,cohort,ids,seed,updates=23220):
    plan=[];pending_ids=None;pending_cut=None;traversal=0
    while len(plan)<updates:
        traversal+=1;g=torch.Generator(device=pop.device).manual_seed(seed+10000*traversal)
        order=mother_order(cohort,ids,g);cuts=torch.randint(56,253,(len(ids),),device=pop.device,generator=g).float()
        if pending_ids is not None:
            need=64-len(pending_ids);take=torch.cat([pending_ids,order[:need]]);cut=torch.cat([pending_cut,cuts[:need]])
            counts=pop.history_counts(take,cut);cap=next(c for c in BUCKETS if c>=28+int(counts.max().clamp_max(292)))
            plan.append((take,cut,cap));order=order[need:];cuts=cuts[need:]
        counts=torch.cat([pop.history_counts(a,b) for a,b in zip(order.split(1024),cuts.split(1024))])
        batches=full_batches_by_bucket(order,cuts,counts,g);pending_ids=None;pending_cut=None
        for a,b,c in batches:
            if len(a)==64:plan.append((a,b,c))
            else:pending_ids=a;pending_cut=b
        if len(plan)>=updates:break
    assert all(len(a)==64 for a,b,c in plan[:updates])
    return plan[:updates]
