"""Protocol secondary Full-FT/Scratch-FT, L14, seed1101, 10%/100%.

No GA loss or future-query targets. Selection uses val_tune only. Clinical
predictions stay ephemeral; only metadata, curves and weights back up to Drive.
"""
from pathlib import Path
import os,sys,json,time,hashlib,random,traceback,copy,shutil
import numpy as np,pandas as pd,torch
from torch import nn
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
from a3_model import EngineeringA3
from cache_representations_cloud import history_batch,encode,sha
from real_pipeline import load_pack
from frozen_labels import derive,HASHES
R=Path(os.environ.get('S5_RUN_DIR','./s5_run'));O=R/'outputs';PRIVATE=R/'private_finetune'
DRIVE=Path(os.environ.get('S5_BACKUP_DIR','./s5_backup'))

def put(p,d):
    p.parent.mkdir(exist_ok=True,parents=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(d,indent=2));q.replace(p)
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

def main():
    PRIVATE.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=True
    assert json.loads((O/'encoding_manifest.json').read_text())['all_done'],'S5 frozen cache must finish first'
    cfg=json.loads((R/'config/finetune_v1.json').read_text());cfg['executed_script_sha256']=sha(Path(__file__));pack=R/'data/train_pack'
    pop,c,d,_,_=load_pack(pack);lab=derive(pack,d).set_index('pregnancy_seq').reindex(c.pregnancy_seq).reset_index();del d
    vm=np.unique(c.loc[c.year.eq(2022),'mother_seq']);np.random.default_rng(5202).shuffle(vm);tm=set(vm[:len(vm)//2])
    tune=c.year.eq(2022)&c.mother_seq.isin(tm);cal=c.year.eq(2022)&~c.mother_seq.isin(tm)
    plan=json.loads((R/'config/checkpoint_plan.json').read_text());source=next(j for j in plan if j['arm']=='A3' and j['seed']==1101)
    assert sha(Path(source['Drive_path']))==source['sha256']
    base=torch.load(source['Drive_path'],map_location='cpu',weights_only=False)['model']
    results=[]
    for endpoint,col in [('GDM','gdm_main_24_28'),('SGA','sga_china2021'),('LGA','lga_china2021')]:
        risk=lab.delivery_ga_day.ge(98)&lab[col].notna()
        if endpoint=='GDM':risk&=~(lab.gdm_documented&lab.gdm_documented_document_ga_day.lt(98));risk&=~lab.ogtt_any_first_abnormal_available_ga_day.lt(98)
        y=lab[col].fillna(False).astype(int).to_numpy();yt=torch.as_tensor(y,device='cuda',dtype=torch.float32)
        dev=np.flatnonzero(risk&c.year.le(2021));tu=np.flatnonzero(risk&tune);ca=np.flatnonzero(risk&cal)
        for fraction in [.1,1.]:
            for seed in ([4101,4102,4103,4104,4105] if fraction<1 else [4101]):
                tr=dev[draw(c.mother_seq.to_numpy()[dev],y[dev],fraction,seed)]
                for kind in ['Full-FT','Scratch-FT']:
                    group=[]
                    for lr in [1e-5,5e-5]:
                        if (R/'STOP_BUDGET').exists():raise RuntimeError('STOP_S5_BUDGET')
                        key=f'{kind}_{endpoint}_f{fraction:g}_s{seed}_lr{lr:g}'
                        out=O/'finetune_jobs'/key;out.mkdir(exist_ok=True,parents=True)
                        assert not (out/'complete.json').exists(),'NO_OVERWRITE_FT_COMPLETED_JOB'
                        random.seed(1101);np.random.seed(1101);torch.manual_seed(1101);torch.cuda.manual_seed_all(1101)
                        m=EngineeringA3().cuda()
                        if kind=='Full-FT':m.load_state_dict(base)
                        torch.manual_seed(8335);head=nn.Linear(1024,1).cuda()
                        opt=torch.optim.AdamW(list(m.parameters())+list(head.parameters()),lr=lr,betas=(.9,.999),weight_decay=.01,fused=True)
                        g=torch.Generator(device='cuda').manual_seed(1101+seed)
                        hist=[];best=-np.inf;best_state=None;best_epoch=0;start=time.time()
                        for epoch in range(1,6):
                            m.train();head.train();loss_sum=0.;n=0
                            for ix,b in batches(pop,tr,True,g):
                                if (R/'STOP_BUDGET').exists():raise RuntimeError('STOP_S5_BUDGET')
                                opt.zero_grad(set_to_none=True);logit=head(encode(m,b)).flatten();loss=nn.functional.binary_cross_entropy_with_logits(logit,yt[ix])
                                assert torch.isfinite(loss),'STOP_NAN_FT'
                                loss.backward();torch.nn.utils.clip_grad_norm_(list(m.parameters())+list(head.parameters()),1.);opt.step()
                                loss_sum+=loss.item()*len(ix);n+=len(ix)
                            pu=inference(pop,m,head,tu);auc=float(roc_auc_score(y[tu],pu));hist.append({'epoch':epoch,'train_loss':loss_sum/n,'val_tune_AUROC':auc,'terminal_GA_loss':0.0,'future_target_pool_used':False})
                            if auc>best:
                                best=auc;best_epoch=epoch;best_state={'model':{k:v.detach().cpu().clone() for k,v in m.state_dict().items()},'head':{k:v.detach().cpu().clone() for k,v in head.state_dict().items()}}
                            put(out/'history.json',{'history':hist,'selected_epoch':best_epoch,'elapsed_seconds':time.time()-start})
                            # Rolling full resumable state; never include patient
                            # rows, predictions, subsets or labels in this file.
                            rolling=R/'ft_latest.pt';torch.save({'model':m.state_dict(),'head':head.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch,'history':hist,'best_state':best_state,'best_epoch':best_epoch,'best_val_tune_AUROC':best,'generator_state':g.get_state(),'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'kind':kind,'seed':1101,'draw_seed':seed,'lr':lr,'config':cfg},rolling)
                            target=DRIVE/key/'latest.pt';target.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(rolling,target);assert sha(rolling)==sha(target),'STOP_DRIVE_FT_SHA'
                            if epoch-best_epoch>=2:break
                        last=R/'ft_last.pt';torch.save({'model':m.state_dict(),'head':head.state_dict(),'epoch':epoch,'config':cfg},last)
                        m.load_state_dict(best_state['model']);head.load_state_dict(best_state['head'])
                        selected=R/'ft_selected.pt';torch.save({**best_state,'epoch':best_epoch,'config':cfg,'kind':kind,'endpoint':endpoint,'fraction':fraction,'draw_seed':seed},selected)
                        record={'key':key,'model':kind,'endpoint':endpoint,'fraction':fraction,'draw_seed':seed,'pretraining_seed':1101,'lr':lr,'selected_epoch':best_epoch,'val_tune_AUROC':best,'train_n':len(tr),'train_events':int(y[tr].sum()),'elapsed_seconds':time.time()-start,'terminal_GA_loss_asserted_zero':True,'label_code_sha256':HASHES,'source_checkpoint_sha256':source['sha256'] if kind=='Full-FT' else None,'checkpoints':{}}
                        for name,p in [('selected',selected),('last',last)]:
                            dest=DRIVE/key/(name+'.pt');shutil.copyfile(p,dest);h=sha(p);assert sha(dest)==h,'STOP_DRIVE_FT_SHA';record['checkpoints'][name]={'Drive_path':str(dest),'sha256':h,'bytes':p.stat().st_size}
                        # val_cal evaluated for the lr selected on val_tune,
                        # not for each candidate. Keep states on disk locally.
                        private=PRIVATE/(key+'.pt');shutil.copyfile(selected,private)
                        put(out/'complete.json',record);group.append(record)
                        put(O/'finetune_status.json',{'stage':'CANDIDATE_COMPLETE','key':key,'elapsed_seconds':time.time()-start})
                        del m,head,opt,best_state;torch.cuda.empty_cache()
                    chosen=max(group,key=lambda z:z['val_tune_AUROC'])
                    m=EngineeringA3().cuda();head=nn.Linear(1024,1).cuda();ck=torch.load(PRIVATE/(chosen['key']+'.pt'),map_location='cpu',weights_only=False);m.load_state_dict(ck['model']);head.load_state_dict(ck['head'])
                    pred=inference(pop,m,head,ca);name=f'{kind}_{endpoint}_f{fraction:g}_s{seed}'
                    np.savez_compressed(PRIVATE/(name+'.npz'),val_cal_rows=ca,prediction=pred)
                    result={**chosen,'AUROC':float(roc_auc_score(y[ca],pred)),'AUPRC':float(average_precision_score(y[ca],pred)),'Brier':float(brier_score_loss(y[ca],pred)),'diagnostic_validation_only':True}
                    results.append(result);put(O/'finetune_results.json',{'results':results,'complete':False})
                    del m,head,ck;torch.cuda.empty_cache()
    put(O/'finetune_results.json',{'results':results,'complete':True})

if __name__=='__main__':
    try:main()
    except Exception:put(O/'finetune_failure.json',{'traceback':traceback.format_exc(),'time':time.time()});raise
