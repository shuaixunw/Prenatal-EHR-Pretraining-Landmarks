"""Single L4 benchmark or fixed-budget size run; no Drive or test data access."""
from pathlib import Path
import argparse,gc,hashlib,json,math,os,random,sys,time,traceback
import numpy as np
import torch
from arm_models import ArmModel,add_targets,SIZES
from full_stream import build_stream
from real_pipeline import load_pack,epoch_batches,check_archive
import real_pipeline
from optim_math import optimizer
from scientific_step import scientific_update
from exact_encoder import encode,history_batch
R=Path('/content/nc_size_secondary');O=R/'outputs';COMP=['trajectory','reconstruction','category','terminal_GA','next_gap']
real_pipeline.ROOT=R;real_pipeline.OUT=O;real_pipeline.DATA=R/'data'
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()
def put(p,d):
    p.parent.mkdir(exist_ok=True,parents=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2));q.replace(p)
def stopcheck():
    if (R/'STOP_REQUESTED').exists() or (R/'STOP_BUDGET').exists():raise RuntimeError('STOP_BUDGET')
    import shutil
    if shutil.disk_usage(R).free<5_000_000_000:raise RuntimeError('STOP_VM_DISK_SPACE')
def seed_all(seed):random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
def setup(arm,seed,size,updates):
    stopcheck();t=time.time();seed_all(seed)
    pop,c,d,tr,va=load_pack(R/'data/train_pack');assert len(tr)==49533 and c.year.between(2019,2022).all()
    m=ArmModel(arm,size=size).cuda();opt=optimizer(m)
    call=torch.compile(m,mode='default',dynamic=False)
    pool=None
    if arm=='A1':
        keep=c.year.to_numpy()[d.row.to_numpy()]<=2021
        pool=(torch.tensor(d.loc[keep,'feature_index'].to_numpy(),device='cuda',dtype=torch.long),torch.tensor(d.loc[keep,'normalized_value'].to_numpy(),device='cuda',dtype=torch.float32))
    del d
    plan=build_stream(pop,c,tr,seed,updates=updates)
    vb,vg,_=epoch_batches(pop,c,va,5300);validation=[]
    for ids,cut,cap in vb:
        b=pop.batch(ids,cut,cap,pop.uniforms(len(ids),vg));validation.append(add_targets(pop,b,vg,arm,pool,None))
    return pop,c,m,opt,call,pool,plan,validation,time.time()-t
def validation_loss(m,validation):
    m.eval();num=torch.zeros(5,device='cuda');den=torch.zeros(5,device='cuda');t=time.time()
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for b in validation:
            stopcheck();_,a,z=m(b);num+=a;den+=z
    vals=num/den.clamp_min(1);loss=float(vals.sum())
    assert math.isfinite(loss),'STOP_NONFINITE_VALIDATION'
    return loss,vals,time.time()-t
def benchmark():
    check_archive();records=[]
    for size in ['small','medium']:
        for arm in ['A1','A3','A4']:
            stopcheck();pop,c,m,opt,call,pool,plan,vb,setup_seconds=setup(arm,5301,size,100)
            m.train();nums=torch.zeros(5,device='cuda');dens=torch.zeros(5,device='cuda');counts=torch.zeros(52,device='cuda',dtype=torch.long)
            torch.cuda.reset_peak_memory_stats();times=[];caps=[]
            for u in range(100):
                stopcheck();t=time.time();scientific_update(arm,5301,u,plan,pop,pool,None,m,call,opt,nums,dens,counts)
                torch.cuda.synchronize();times.append(time.time()-t);caps.append(plan[u][2])
                if (u+1)%25==0:put(O/'benchmark_status.json',dict(size=size,arm=arm,completed_updates=u+1,required=100))
            loss,vals,vtime=validation_loss(m,vb)
            # FP32 extraction timing includes history construction and device-to-host.
            extraction={}
            for week in [14,24]:
                ids=torch.arange(len(c),device='cuda');cut=torch.full((len(c),),week*7.,device='cuda')
                counts_hist=torch.cat([pop.history_counts(i,k) for i,k in zip(ids.split(256),cut.split(256))]);order=counts_hist.argsort(stable=True)
                batches=list(order.split(64));sample=np.linspace(0,len(batches)-1,40,dtype=int);tt=time.time();torch.cuda.synchronize()
                for j in sample:
                    ix=batches[j];cap=next(v for v in [64,128,192,256,320] if v>=28+int(counts_hist[ix].clamp_max(292).max()))
                    cutoff=torch.full((len(ix),),week*7.,device='cuda')
                    with torch.inference_mode():a=encode(m.net,history_batch(pop,ix,cutoff,cap)).cpu().numpy()
                    assert a.shape[1]==2*SIZES[size]['hidden'] and a.dtype==np.float32
                torch.cuda.synchronize();extraction[str(week)]={'measured_batches':40,'seconds':time.time()-tt,'total_batches':len(batches)}
            row=dict(size=size,arm=arm,updates=100,parameter_count=sum(p.numel() for p in m.parameters()),
                update_seconds=times,mean_last50_seconds=float(np.mean(times[-50:])),
                compilation_and_first100_seconds=sum(times),buckets_seen=sorted(set(caps)),setup_seconds=setup_seconds,
                validation_seconds=vtime,validation_objective=loss,peak_VRAM_bytes=torch.cuda.max_memory_allocated(),
                FP32_extraction=extraction,terminal_GA_zero=True,A3_OGTT_excluded=arm=='A3',benchmark_weights_discarded=True)
            records.append(row);put(O/'benchmark_results.json',{'records':records,'complete':False,'scientific_training_started':False})
            del pop,c,m,opt,call,pool,plan,vb;gc.collect();torch.cuda.empty_cache();torch._dynamo.reset()
    put(O/'benchmark_results.json',{'records':records,'complete':True,'scientific_training_started':False,
        'GPU':torch.cuda.get_device_name(0),'torch':torch.__version__})
    print('ALL_SIX_100STEP_BENCHMARKS_COMPLETE',flush=True)
def train(size,arm,seed):
    key=f'{size}_{arm}_{seed}';out=R/'jobs'/key;assert not out.exists(),'STOP_EXISTING_ATTEMPT'
    out.mkdir(parents=True);pop,c,m,opt,call,pool,plan,vb,setup_seconds=setup(arm,seed,size,23220)
    history=[];best=math.inf;best_epoch=0;begin=time.time()
    for epoch in range(1,31):
        stopcheck();m.train();nums=torch.zeros(5,device='cuda');dens=torch.zeros(5,device='cuda');counts=torch.zeros(52,device='cuda',dtype=torch.long);t=time.time()
        for u in range((epoch-1)*774,epoch*774):scientific_update(arm,seed,u,plan,pop,pool,None,m,call,opt,nums,dens,counts)
        torch.cuda.synchronize();seconds=time.time()-t;vl,vals,vseconds=validation_loss(m,vb)
        assert not history or vl<=10*history[0]['validation_objective'],'STOP_VALIDATION_DIVERGENCE'
        if vl<best:
            best=vl;best_epoch=epoch
            p=out/'selected.pt';tmp=out/'selected.pending'
            torch.save({'model':m.net.state_dict(),'size':size,'arm':arm,'seed':seed,'epoch':epoch,'updates':epoch*774},tmp)
            expected=sha(tmp);tmp.replace(p);assert sha(p)==expected,'STOP_VM_SELECTED_SHA'
        row=dict(epoch=epoch,updates=epoch*774,training_objective=float((nums/dens.clamp_min(1)).sum()),
            validation_objective=vl,training_components=dict(zip(COMP,(nums/dens.clamp_min(1)).cpu().tolist())),
            validation_components=dict(zip(COMP,vals.cpu().tolist())),training_component_counts=dict(zip(COMP,dens.cpu().tolist())),
            target_counts=counts.cpu().tolist(),last_lr=opt.param_groups[0]['lr'],training_seconds=seconds,
            validation_seconds=vseconds,e_best=best_epoch,GA_zero_asserted=True,A3_OGTT_exclusion_asserted=arm=='A3')
        history.append(row);put(out/'training_history.json',history)
        put(O/'training_status.json',dict(key=key,last_epoch=epoch,e_best=best_epoch,last=row,elapsed_seconds=time.time()-begin))
        print('SIZE_EPOCH_COMPLETE',key,epoch,vl,flush=True)
    torch.save({'model':m.net.state_dict(),'size':size,'arm':arm,'seed':seed,'epoch':30,'updates':23220},out/'last.pt')
    result=dict(key=key,size=size,arm=arm,seed=seed,epochs=30,updates=23220,selected_epoch=best_epoch,
                setup_seconds=setup_seconds,training_wall_seconds=time.time()-begin,
                selected_SHA256=sha(out/'selected.pt'),last_SHA256=sha(out/'last.pt'),
                GA_zero_asserted_every_update=True,A3_OGTT_excluded_every_update=arm=='A3')
    put(out/'complete.json',result)
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['benchmark','train']);p.add_argument('--size');p.add_argument('--arm');p.add_argument('--seed',type=int);a=p.parse_args()
    try:
        O.mkdir(exist_ok=True);torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
        torch._dynamo.config.recompile_limit=64;torch._dynamo.config.accumulated_recompile_limit=512
        assert torch.cuda.get_device_name(0)=='NVIDIA L4' and torch.__version__=='2.11.0+cu130'
        benchmark() if a.mode=='benchmark' else train(a.size,a.arm,a.seed)
    except Exception:
        put(O/'worker_failure.json',{'time':time.time(),'traceback':traceback.format_exc()});raise
