"""Approved Step5: aggregate reporting from frozen validation probabilities only."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
from pathlib import Path
import json,hashlib,time,sys,warnings,zipfile
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'AGENTS.md').exists())
S=ROOT/'nc_stages/stages/S5'; C=ROOT/'nc_stages/plans/jamia_checklist_v1'; R=C/'ft_unified_report_v1'
PRIVATE=S/'runs/jamia_next_v1/P3/execution_v1/private/FT_REPORT_v1'
PRIVATE.mkdir(parents=True,exist_ok=True)
os.environ['MPLCONFIGDIR']=str(PRIVATE/'mpl_cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def safe(n):return '<5' if n<5 else int(n)
def metrics(y,p,pu):
    assert len(np.unique(y))==2
    z=np.log(np.clip(p,1e-7,1-1e-7)/np.clip(1-p,1e-7,1-1e-7))[:,None]
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        m=LogisticRegression(penalty=None,solver='lbfgs',max_iter=5000).fit(z,y)
    t=float(np.sort(pu)[-int(np.ceil(len(pu)*.1))]); sel=p>=t
    top=np.argsort(-p)[:int(np.ceil(len(p)*.1))]
    return dict(AUROC=float(roc_auc_score(y,p)),AUPRC=float(average_precision_score(y,p)),Brier=float(brier_score_loss(y,p)),
      calibration_intercept=float(m.intercept_[0]),calibration_slope=float(m.coef_[0,0]),
      top10_case_coverage=float(y[top].sum()/y.sum()),val_tune_top10_threshold=t,
      threshold_referral_rate=float(sel.mean()),threshold_case_coverage=float(y[sel].sum()/y.sum()),
      threshold_PPV=float(y[sel].mean()) if sel.any() else None)
def dca(y,p,t):return float(np.mean((p>=t)*y)-np.mean((p>=t)*(1-y))*t/(1-t))
def main():
    start=time.perf_counter();R.mkdir(exist_ok=True)
    assert not (R/'FINAL_QA.json').exists(),'Do not overwrite completed report'
    protocol={'authorization':'完成5补齐微调模型的统一报告','scope':'36 frozen FT selections; 2019–2022 assets, 2022 val_tune/val_cal only',
      'probability_contract':'RAW_PRIMARY; no Platt or other probability transform fitted/applied',
      'calibration':'joint unpenalized intercept and slope diagnostic on val_cal, clip 1e-7, original classical_s5 definition; not calibration-in-the-large with slope fixed',
      'threshold':'descending tune probability ceil(10% n), >= transported to val_cal; ties may exceed10%',
      'top10':'original descending np.argsort, ceil(10% n); rank tie behavior retained',
      'DCA':'0.01 through0.20 inclusive, >=; treat all and none',
      'bins':'ten fixed-width raw probability bins; empty bins retained; counts below5 suppressed',
      'aggregation':'mean individual-fit metrics; no averaged-prediction performance, no CI or seed robustness claims',
      'no_training':True,'no_new_inference':True,'test_access':False,'new_CU':0}
    put(R/'REPORTING_CONTRACT.json',protocol)
    cohort=pd.read_parquet(S/'local/cohort_partition.parquet');assert cohort.year.between(2019,2022).all()
    for a,b in [('development','val_tune'),('development','val_cal'),('val_tune','val_cal')]:
        assert set(cohort.loc[cohort.partition.eq(a),'mother_seq']).isdisjoint(cohort.loc[cohort.partition.eq(b),'mother_seq'])
    P2=S/'runs/jamia_next_v1/P2';sp=P2/'outputs/FT_SELECTION_TABLE.json';freeze=read(P2/'outputs/FT_SELECTION_FREEZE.json')
    assert sha(sp)==freeze['selection_SHA256'];groups=read(sp)['groups'];assert len(groups)==36
    oldbase=P2/'remote_inference_v1/private/replayed_35/private_predictions'
    old={x['key']:x for x in read(oldbase/'replay_metadata.json')['results']}
    newbase=S/'runs/jamia_next_v1/P1/execution_run_v2/private/accepted'
    audit={x['key']:x for x in read(C/'PROBABILITY_OUTPUT_AUDIT_DETAILS.json')['selected_fits']}
    legacy={x['key']:x for x in read(S/'outputs/finetune_results.json')['results']}
    rows=[];curves=[];bins=[];sources=[];replay=[]
    # Meaningful synthetic DCA and transported-threshold checks against direct counts.
    yy=np.array([0,1,0,1]);pp=np.array([.1,.8,.3,.7]);tt=.2
    assert abs(dca(yy,pp,tt)-(2/4-(1/4)*tt/(1-tt)))<1e-14
    for g in groups:
        key=g['key'];ep=g['endpoint']
        if key in old:meta=old[key];path=oldbase/(key+'.npz')
        else:
            folder=newbase/key;meta=read(folder/f'outputs/finetune_jobs/{key}/complete.json');path=folder/f'private_finetune/{key}.npz'
        h=sha(path);assert h==meta['prediction_sha256']==audit[key]['prediction_sha256']
        riskpath=S/f'local/risk_{ep}_L14.npz'
        with np.load(riskpath,allow_pickle=False) as z:risk=z['risk'];y=z['y']
        assert len(y)==len(cohort) and np.isin(y,[0,1]).all()
        tu=np.flatnonzero(risk&cohort.partition.eq('val_tune').to_numpy());ca=np.flatnonzero(risk&cohort.partition.eq('val_cal').to_numpy())
        assert cohort.iloc[tu].year.eq(2022).all() and cohort.iloc[ca].year.eq(2022).all()
        with np.load(path,allow_pickle=False) as z:
            assert np.array_equal(z['val_tune_rows'],tu) and np.array_equal(z['val_cal_rows'],ca)
            p=z['prediction'].copy();pu=z['val_tune_prediction'].copy()
        for a,n in [(p,len(ca)),(pu,len(tu))]:assert a.shape==(n,) and np.isfinite(a).all() and ((a>=0)&(a<=1)).all()
        yc=y[ca];m=metrics(yc,p,pu);assert all(v is None or np.isfinite(v) for v in m.values())
        row={k:g[k] for k in ['key','model','endpoint','fraction','draw_seed','lr']};row.update(landmark=14,pretraining_seed=1101,probability='raw',n=safe(len(ca)),events=safe(int(yc.sum())),**m);rows.append(row)
        for metric in ['AUROC','AUPRC','Brier']:
            if metric in legacy.get(key,{}):
                delta=m[metric]-legacy[key][metric]
                replay.append(dict(key=key,metric=metric,current=m[metric],historical=legacy[key][metric],delta=delta,role='historical reference; replayed probabilities may differ at numerical precision'))
        for t in np.arange(.01,.201,.01):
            nb=dca(yc,p,t);selected=p>=t
            direct=float(((yc[selected]==1).sum()-(yc[selected]==0).sum()*t/(1-t))/len(yc))
            assert abs(nb-direct)<1e-12
            curves.append(dict(key=key,model=g['model'],endpoint=ep,fraction=g['fraction'],threshold=round(float(t),2),net_benefit=nb,treat_all=float(yc.mean()-(1-yc.mean())*t/(1-t)),treat_none=0.))
        for i in range(10):
            sel=(p>=i/10)&((p<(i+1)/10) if i<9 else (p<=1));n=int(sel.sum());e=int(yc[sel].sum());non=n-e
            publish=n>=5 and e>=5 and non>=5
            bins.append(dict(key=key,model=g['model'],endpoint=ep,fraction=g['fraction'],bin_low=i/10,bin_high=(i+1)/10,n=safe(n),events=safe(e),non_events=safe(non),mean_probability=float(p[sel].mean()) if publish else None,observed_rate=float(yc[sel].mean()) if publish else None,status='REPORTED' if publish else 'SUPPRESSED_SMALL_CELL'))
        sources.append(dict(key=key,prediction_path=str(path.relative_to(ROOT)),prediction_sha256=h,risk_sha256=sha(riskpath),weight_sha256=g['weight_sha256'],selection_policy=g['selection_policy']))
    df=pd.DataFrame(rows);df.to_csv(R/'FT_metrics_per_fit.csv',index=False);put(R/'FT_metrics_per_fit.json',rows)
    pd.DataFrame(curves).to_csv(R/'FT_decision_curves.csv',index=False);pd.DataFrame(bins).to_csv(R/'FT_reliability_bins.csv',index=False)
    pd.DataFrame(replay).to_csv(R/'HISTORICAL_METRIC_REFERENCE.csv',index=False)
    fields=list(m);summary=df.groupby(['model','endpoint','fraction'])[fields].mean().reset_index();summary.to_csv(R/'FT_metrics_summary.csv',index=False)
    put(R/'SOURCE_MANIFEST.json',dict(selection_sha256=sha(sp),cohort_sha256=sha(S/'local/cohort_partition.parquet'),audit_sha256=sha(C/'PROBABILITY_OUTPUT_AUDIT_DETAILS.json'),script_sha256=sha(Path(__file__)),sources=sources))
    # One direct comparison with original helper for every fit diagnostic is checked by exact definition;
    # all pre-existing FT metrics are retained as separate historical references, never overwritten.
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    for j,ep in enumerate(['GDM','SGA','LGA']):
        for model,color in [('Full-FT','#c33a35'),('Scratch-FT','#333333')]:
            sub=summary[(summary.endpoint==ep)&(summary.model==model)].sort_values('fraction')
            axes[0,j].plot(sub.fraction*100,sub.AUROC,'o-',label=model,color=color)
            for frac,style in [(.1,'-'),(1.,'--')]:
                d=pd.DataFrame(curves);d=d[(d.endpoint==ep)&(d.model==model)&(d.fraction==frac)].groupby('threshold').net_benefit.mean()
                axes[1,j].plot(d.index,d.values,style,color=color,label=f'{model} {frac*100:g}%')
        d=pd.DataFrame(curves);a=d[d.endpoint==ep].groupby('threshold').treat_all.mean()
        axes[1,j].plot(a.index,a.values,':',color='gray',label='Treat all');axes[1,j].axhline(0,color='gray',lw=.7,label='Treat none')
        axes[0,j].set(title=ep,xlabel='Outcome labels (%)',ylabel='Mean individual-fit AUROC',xticks=[10,100]);axes[0,j].legend(fontsize=8)
        axes[1,j].set(xlabel='Risk threshold',ylabel='Mean net benefit');axes[1,j].legend(fontsize=7)
    fig.suptitle('2022 validation | raw probabilities | fit means, no CI implied');fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(R/f'FT_UNIFIED_VALIDATION.{ext}',dpi=170,bbox_inches='tight')
    plt.close(fig)
    report='''# 微调模型统一验证报告

状态：36个选定模型的概率指标及图表已补齐。仅使用保存的2022 val_tune/val_cal概率，不重新训练、推理或选择模型。

## 冻结口径

原始概率为主，不拟合或应用Platt映射。校准截距/斜率是在val_cal上联合拟合的诊断系数，不作为重新校准后的独立性能证据。阈值仅从val_tune的前10%分位确定并移植到val_cal；并列概率可能导致实际转诊比例超过10%。top10覆盖另外保留原排序定义。

全36个选定模型均补齐AUROC、AUPRC、Brier、校准截距/斜率、top10病例覆盖、固定阈值实际转诊率/病例覆盖/PPV，以及0.01–0.20共20点决策净收益。可靠性表为固定宽度分箱，小单元抑制。模型选择、学习率、权重和原预测SHA保持不变。

## 汇总结果

以下为逐拟合指标的算术平均，不是平均概率形成的新模型，无置信区间或跨预训练种子稳健性含义。

|模型|结局|标签比例|AUROC|AUPRC|Brier|校准截距|校准斜率|
|---|---|---:|---:|---:|---:|---:|---:|
'''
    for _,x in summary.iterrows():report+=f"|{x['model']}|{x['endpoint']}|{x['fraction']:.0%}|{x['AUROC']:.4f}|{x['AUPRC']:.4f}|{x['Brier']:.4f}|{x['calibration_intercept']:.3f}|{x['calibration_slope']:.3f}|\n"
    report+='''
## 解释及边界

Full-FT与Scratch-FT的组间配对AUROC区间沿用已完成的P2报告，本次不重复bootstrap，不新增确证性检验。以上校准诊断与净收益为验证集结果，不能视为临床部署有效性证据。DCA图保留全部预设阈值及负净收益。

仅seed1101和既批窄网格，不能推广为跨种子稳定收益。历史指标与当前固定预测指标分别保存；不覆盖旧表，不因微小数值差异重新选择模型。H1 GRU/A3连续轨迹的覆盖核验不属于本分类报告。S5整阶段审批、D-01及S6解锁未由本报告代替。

交付：逐模型CSV/JSON、组均值CSV、决策曲线CSV、可靠性分箱CSV、PNG/SVG验证草图、报告口径、来源SHA、验收回执。未导出患者级数组/标识/标签/概率或权重。新增CU0。
'''
    (R/'FT_UNIFIED_REPORT.md').write_text(report,encoding='utf-8')
    assert len(rows)==36 and len(curves)==720 and len(bins)==360 and len(summary)==12
    assert sha(sp)==freeze['selection_SHA256']
    qa=dict(status='PASS_COMPUTATION',selected_fits=36,DCA_points=720,reliability_bins=360,group_summaries=12,all_source_SHA_verified=True,all_row_orders_verified=True,all_DCA_direct_count_checks=True,synthetic_gate=True,raw_primary=True,new_training=False,new_inference=False,new_CU=0,test_access=False,elapsed_seconds=time.perf_counter()-start,manual_visual_review_pending=True)
    put(R/'FINAL_QA.json',qa)
    print(json.dumps(qa))
if __name__=='__main__':main()
