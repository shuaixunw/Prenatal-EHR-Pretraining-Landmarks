"""One fixed-budget S4a arm/seed; epoch full checkpoints; no test data."""
import argparse,os,sys,json,time,math,random,hashlib,traceback
from pathlib import Path
import numpy as np,torch
from arm_models import ArmModel,add_targets
from full_stream import build_stream
import gpu_pipeline
from real_pipeline import ROOT,load_pack,epoch_batches,EXPECTED_ZIP
from optimization_benchmark import optimizer,lr_at
P='ec4f6e51b7f89665c81f1c16af12dc0ec5d85cf90abfc78f47c790a4512b06dc'
COMP=['trajectory','reconstruction','category','terminal_GA','next_gap']
def emit(p,d):
    q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(d,indent=2));q.replace(p)
def main(arm,seed):
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    torch._dynamo.config.recompile_limit=64;torch._dynamo.config.accumulated_recompile_limit=512
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    if arm=='A3+':gpu_pipeline.EXCLUDED=()
    else:gpu_pipeline.EXCLUDED=(29,30,31)
    run=ROOT/'jobs'/f'{arm.replace("+","plus")}_{seed}';out=run/'outputs';ck=run/'checkpoints'
    for p in [out,ck]:p.mkdir(parents=True,exist_ok=True)
    started_setup=time.time();pop,cohort,dynamic,train,val=load_pack(ROOT/'data/train_pack')
    m=ArmModel(arm).cuda();opt=optimizer(m);use_compile=json.loads((ROOT/'outputs/preflight.json').read_text())['use_compile'];call=torch.compile(m,mode='default',dynamic=False) if arm!='GRU' and use_compile else m
    pool=ga=None;ga_scale=None
    if arm in ['A1','A2']:
        keep=cohort.year.to_numpy()[dynamic.row.to_numpy()]<=2021
        pool=(torch.tensor(dynamic.loc[keep,'feature_index'].to_numpy(),device='cuda',dtype=torch.long),torch.tensor(dynamic.loc[keep,'normalized_value'].to_numpy(),device='cuda',dtype=torch.float32))
    if arm=='A2':
        o=__import__('pandas').read_parquet(ROOT/'data/train_pack/outcomes.parquet').set_index('pregnancy_seq').reindex(cohort.pregnancy_seq)
        y=o.delivery_ga_day.to_numpy(float);fit=y[cohort.year.le(2021)];fit=fit[np.isfinite(fit)];mu=float(fit.mean());sd=float(fit.std())
        good=np.isfinite(y);ga=(torch.tensor(np.nan_to_num((y-mu)/sd),device='cuda',dtype=torch.float32),torch.tensor(good,device='cuda'));ga_scale={'mean_days':mu,'sd_days':sd,'fit_years':[2019,2020,2021],'fit_n':len(fit)}
    del dynamic
    plan=build_stream(pop,cohort,train,seed)
    vb,vg,_=epoch_batches(pop,cohort,val,5300);validation=[]
    for ids,cut,cap in vb:
        b=pop.batch(ids,cut,cap,pop.uniforms(len(ids),vg));validation.append(add_targets(pop,b,vg,arm,pool,ga))
    history=[];best=math.inf;best_epoch=0;start_epoch=1;elapsed_prior=0.
    existing=sorted(ck.glob('epoch_*.pt'))
    if existing:
        d=torch.load(existing[-1],map_location='cuda',weights_only=False)
        assert d['arm']==arm and d['model_seed']==seed and d['protocol_sha256']==P and d['zip_sha256']==EXPECTED_ZIP
        m.net.load_state_dict(d['model']);opt.load_state_dict(d['optimizer']);history=d['history'];best=d['best'];best_epoch=d['best_epoch'];start_epoch=d['epoch']+1;elapsed_prior=d['elapsed_training_wall_seconds']
        torch.set_rng_state(d['cpu_rng'].cpu());torch.cuda.set_rng_state_all([x.cpu() for x in d['cuda_rng']])
        emit(out/'resume.json',{'last_epoch':d['epoch'],'next_epoch':start_epoch,'time':time.time(),'deterministic_stream_regenerated':True})
    setup=time.time()-started_setup;begin=time.time()
    emit(out/'status.json',{'stage':'TRAINING','arm':arm,'seed':seed,'setup_seconds':setup,'GA_scaling':ga_scale,'updates_total':23220,'sampler':'full64 cross-traversal carry; query seed=seed+100000000+global_update','validation_seed':5300,'S3_comparability':'same initial Large weights, objective,optimizer,lr/updates,corpus/buckets; S4 full64 carry vs S3 partial61; independent per-update query RNG so not bitwise learning curves'})
    for epoch in range(start_epoch,31):
        m.train();t=time.time();nums=torch.zeros(5,device='cuda');dens=torch.zeros(5,device='cuda');target_counts=torch.zeros(52,device='cuda',dtype=torch.long)
        for u in range((epoch-1)*774,epoch*774):
            if (ROOT/'STOP_REQUESTED').exists():raise RuntimeError('STOP_REQUESTED_BUDGET_OR_CONTROL')
            ids,cut,cap=plan[u];g=torch.Generator(device='cuda').manual_seed(seed+100000000+u)
            b=add_targets(pop,pop.batch(ids,cut,cap,pop.uniforms(64,g)),g,arm,pool,ga)
            if arm=='A3':
                assert not torch.isin(b['qfid'][b['qvalid']],torch.tensor([29,30,31],device='cuda')).any(),'A3_OGTT_TARGET_LEAK'
            for group in opt.param_groups:group['lr']=lr_at(u+1)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):loss,num,den=call(b)
            if not torch.isfinite(loss).item():raise RuntimeError('STOP_NAN_LOSS')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1,foreach=True)
            if not torch.isfinite(norm).item():raise RuntimeError('STOP_NAN_GRADIENT')
            if arm!='A2':
                assert num[3].item()==0,'FORBIDDEN_GA_LOSS'
                if hasattr(m.net,'delivery_ga'):assert all(p.grad is None for p in m.net.delivery_ga.parameters()),'FORBIDDEN_GA_GRADIENT'
            opt.step();nums+=num.detach();dens+=den.detach()
            if arm in ['A3','A3+','GRU']:target_counts+=torch.bincount(b['qfid'][b['qvalid']],minlength=52)
        torch.cuda.synchronize();train_seconds=time.time()-t;m.eval();vnum=torch.zeros(5,device='cuda');vden=torch.zeros(5,device='cuda');vt=time.time()
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            for b in validation:
                _,a,z=m(b);vnum+=a;vden+=z
        vals=vnum/vden.clamp_min(1);val_loss=float(vals.sum())
        if not math.isfinite(val_loss) or (history and val_loss>10*history[0]['validation_objective']):raise RuntimeError('STOP_NAN_OR_10X_VALIDATION_DIVERGENCE')
        if val_loss<best:best=val_loss;best_epoch=epoch
        row={'epoch':epoch,'updates':epoch*774,'training_objective':float((nums/dens.clamp_min(1)).sum()),'validation_objective':val_loss,'training_components':dict(zip(COMP,(nums/dens.clamp_min(1)).cpu().tolist())),'validation_components':dict(zip(COMP,vals.cpu().tolist())),'training_component_counts':dict(zip(COMP,dens.cpu().tolist())),'target_counts':target_counts.cpu().tolist(),'last_lr':opt.param_groups[0]['lr'],'training_seconds':train_seconds,'validation_seconds':time.time()-vt,'e_best':best_epoch,'GA_zero_asserted':arm!='A2','A3_OGTT_exclusion_asserted':arm=='A3'}
        history.append(row);elapsed=elapsed_prior+time.time()-begin
        payload={'arm':arm,'model_seed':seed,'model':m.net.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch,'updates':epoch*774,'best':best,'best_epoch':best_epoch,'history':history,'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'sampler':'deterministic full-stream plan, per-update independent query/mask RNG','protocol_sha256':P,'zip_sha256':EXPECTED_ZIP,'route_sha256':json.loads((ROOT/'config/authorization.json').read_text())['S4b_route_sha256'],'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'code').glob('*.py')},'elapsed_training_wall_seconds':elapsed,'GA_scaling':ga_scale,'microbatch':64,'accumulation':1}
        tmp=ck/f'epoch_{epoch:02d}.tmp';torch.save(payload,tmp);tmp.replace(ck/f'epoch_{epoch:02d}.pt');emit(out/'training_history.json',history)
        emit(out/'status.json',{'stage':'TRAINING','arm':arm,'seed':seed,'last_epoch':epoch,'e_best':best_epoch,'elapsed_training_wall_seconds':elapsed,'last':row})
        from stage_backup import backup
        backup(run)
        print('EPOCH_COMPLETE',arm,seed,epoch,val_loss,flush=True)
    elapsed=elapsed_prior+time.time()-begin
    emit(out/'status.json',{'stage':'COMPLETE','arm':arm,'seed':seed,'epochs':30,'updates':23220,'e_best':best_epoch,'selected_validation_objective':best,'selected_checkpoint':f'epoch_{best_epoch:02d}.pt','last_checkpoint':'epoch_30.pt','setup_seconds':setup,'elapsed_training_wall_seconds':elapsed,'GA_zero_asserted_every_update':arm!='A2','A3_OGTT_excluded_every_update':arm=='A3','no_early_stopping':True})
    from stage_backup import backup
    backup(run)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arm',required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args()
    try:main(a.arm,a.seed)
    except Exception as e:
        error=ROOT/'outputs/worker_error.json';emit(error,{'arm':a.arm,'seed':a.seed,'reason':str(e),'traceback':traceback.format_exc(),'time':time.time()});raise
