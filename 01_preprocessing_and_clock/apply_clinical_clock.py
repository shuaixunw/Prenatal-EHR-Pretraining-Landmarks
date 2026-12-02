"""Implement researcher-approved clock. Existing sources and clock-v1 remain read-only.

Run with python -B; patient-level dates/IDs only in local/. No test labels read.
"""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib,json,time,re
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow.dataset as ds

ROOT=Path(__file__).resolve().parents[5]
STAGE=ROOT/'v025_supp/nc_stages/stages/S1'
OUT=STAGE/'outputs/clinical_clock_v2'
LOCAL=STAGE/'local/clinical_clock_v2.parquet'
START=time.perf_counter()
assert not OUT.exists() and not LOCAL.exists(), 'Versioned outputs already exist; do not overwrite.'
OUT.mkdir()
HASHES={}
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024**2),b''):h.update(chunk)
    HASHES[str(Path(p).relative_to(ROOT))]=h.hexdigest()
    return h.hexdigest()
def num(n):return '<5' if n<5 else str(int(n))
def stats(s):
    s=pd.Series(s).dropna().astype(float)
    if len(s)<20:return dict(valid_n=len(s))
    return dict(valid_n=len(s),mean=s.mean(),sd=s.std(),median=s.median(),p1=s.quantile(.01),p10=s.quantile(.1),p90=s.quantile(.9),p99=s.quantile(.99),within3_pct=s.abs().le(3).mean()*100,within7_pct=s.abs().le(7).mean()*100)
def csv(name,rows):
    d=pd.DataFrame(rows);out=d.astype(object).copy()
    for col in out:
        if col.endswith('_n'):
            small=pd.to_numeric(d[col],errors='coerce').between(0,4)
            out.loc[small,col]='<5'
            stem=col[:-2]
            if stem+'_pct' in out:out.loc[small,stem+'_pct']='suppressed'
    out.to_csv(OUT/name,index=False,encoding='utf-8-sig',float_format='%.6g')
    return d
def threshold(ga):return np.where(np.asarray(ga)<63,5,7)
assert list(threshold([62,63,97]))==[5,7,7]
assert not (5>threshold([62])[0]) and 6>threshold([62])[0]
assert not (7>threshold([63])[0]) and 8>threshold([63])[0]

candidate=STAGE/'local/clock_candidates.parquet'
# Project only fields required for the approved algorithm; never consume the
# candidate delivery_reverse or delivery_reverse_known_at fields.
cols=['pregnancy_id','patient_id','year','split','delivery_date','archived_clock']
for k in ['prenatal_lmp','admission_lmp','admission_edd']:
    cols.extend([k,k+'_known_at',k+'_source_row',k+'_conflict'])
c=pq.read_table(candidate,columns=cols).to_pandas()
assert len(c)==84927 and c.pregnancy_id.is_unique
dyn=ROOT/'processed_data/cohorts/dynamic52_84927_long.parquet'
pieces=[];raw_n=0
for batch in pq.ParquetFile(dyn).iter_batches(batch_size=300000,columns=['pregnancy_id','feature_id','standard_value','standard_unit','event_time','available_time','count_in_default_view','available_after_delivery','event_id']):
    d=batch.to_pandas();d=d[d.feature_id.eq('L1_crl')].copy();raw_n+=len(d)
    d=d[d.count_in_default_view & ~d.available_after_delivery & d.standard_value.gt(0)&d.standard_unit.eq('mm')&d.available_time.notna()&d.event_time.notna()].copy()
    if len(d):pieces.append(d)
d=pd.concat(pieces,ignore_index=True)
d['scan_day']=pd.to_datetime(d.event_time).dt.normalize()
# Same-day median uses the latest contributing report time; no backdating of
# knowledge. A same-day conflict cannot be resolved using later pregnancy data.
g=d.groupby(['pregnancy_id','scan_day'],as_index=False).agg(crl_mm=('standard_value','median'),crl_known_at=('available_time','max'),crl_source_event_id=('event_id','min'),crl_contributing_n=('event_id','size'))
g['crl_known_at']=pd.to_datetime(g.crl_known_at).dt.normalize()
g['crl_ga_float']=8.052*np.sqrt(g.crl_mm)+23.73
g['crl_ga_day']=np.floor(g.crl_ga_float+.5).astype('int64')
g['crl_anchor']=g.scan_day-pd.to_timedelta(g.crl_ga_day,unit='D')
g['crl_available_ga']=(g.crl_known_at-g.crl_anchor).dt.days
eligible=g.crl_ga_day.lt(98)&g.crl_available_ga.ge(0)&g.crl_available_ga.lt(98)
g=g[eligible].sort_values(['scan_day','crl_known_at','crl_source_event_id']).drop_duplicates('pregnancy_id')
c=c.merge(g,on='pregnancy_id',how='left',validate='one_to_one')
early_lmp=(c.prenatal_lmp_known_at-c.prenatal_lmp).dt.days.between(0,97)
has_crl=c.crl_anchor.notna()
c['anchor_level']=0;c['anchor_type']='excluded_no_anchor'
c['anchor_date']=pd.NaT;c['anchor_known_at']=pd.NaT
c['crl_redated']=False;c['redating_days']=0.0
c['crl_minus_lmp_ga_days']=(c.scan_day-c.prenatal_lmp).dt.days-c.crl_ga_day
c['redating_threshold_days']=np.where(has_crl,threshold(c.crl_ga_day),np.nan)
redate=early_lmp&has_crl&c.crl_minus_lmp_ga_days.abs().gt(c.redating_threshold_days)
c.loc[early_lmp,'anchor_level']=1;c.loc[early_lmp,'anchor_type']='early_prenatal_lmp'
c.loc[early_lmp,'anchor_date']=c.loc[early_lmp,'prenatal_lmp']
c.loc[early_lmp,'anchor_known_at']=c.loc[early_lmp,'prenatal_lmp_known_at']
c.loc[redate,'anchor_date']=c.loc[redate,'crl_anchor'];c.loc[redate,'crl_redated']=True
c.loc[redate,'anchor_type']='early_prenatal_lmp_crl_redated'
c.loc[redate,'redating_days']=(c.loc[redate,'crl_anchor']-c.loc[redate,'prenatal_lmp']).dt.days
# When CRL is used even to retain the LMP, the final dating decision could only
# be known after both contributing documents became available.
checked=early_lmp&has_crl
c.loc[checked,'anchor_known_at']=c.loc[checked,['prenatal_lmp_known_at','crl_known_at']].max(axis=1)
level2=~early_lmp&has_crl
c.loc[level2,'anchor_level']=2;c.loc[level2,'anchor_type']='early_crl_only'
c.loc[level2,'anchor_date']=c.loc[level2,'crl_anchor'];c.loc[level2,'anchor_known_at']=c.loc[level2,'crl_known_at']
for source in ['admission_lmp','admission_edd']:
    take=c.anchor_level.eq(0)&c[source].notna()
    c.loc[take,'anchor_level']=3;c.loc[take,'anchor_type']='retrospective_'+source
    c.loc[take,'anchor_date']=c.loc[take,source];c.loc[take,'anchor_known_at']=c.loc[take,source+'_known_at']
c['retrospective_anchor']=c.anchor_level.eq(3)
c['main_clock_eligible']=c.anchor_level.gt(0)
c['s8_early_anchor_eligible']=c.anchor_level.isin([1,2])
c['maternal_fetal_concordance_eligible']=c.anchor_level.eq(1)&~c.crl_redated
c['anchor_known_ga_days']=(c.anchor_known_at-c.anchor_date).dt.days
c['anchor_knowledge_at_or_after_L14']=c.anchor_known_ga_days.ge(98)
# A shifted LMP can move the earlier LMP document beyond L14 on the final
# clock. This is flagged; the user expressly disallowed exclusion by knowledge.
c['clock_version']='researcher_early_clock_v2'
assert c.loc[c.anchor_level.eq(0),'anchor_date'].isna().all()
assert c.loc[c.anchor_level.eq(2),'crl_available_ga'].lt(98).all()
assert c.loc[c.anchor_level.eq(1),'prenatal_lmp'].notna().all()
assert c.crl_redated.sum()==redate.sum()
c.to_parquet(LOCAL,index=False,compression='zstd')

coverage=[]
for year,sub in [('all_2019_2023',c)]+[(str(y),c[c.year.eq(y)]) for y in range(2019,2024)]:
    for lev in [1,2,3,0]:
        n=int(sub.anchor_level.eq(lev).sum());coverage.append(dict(year=year,level=lev,denominator_n=len(sub),covered_n=n,covered_pct=100*n/len(sub)))
    n=int(sub.s8_early_anchor_eligible.sum());coverage.append(dict(year=year,level='1+2',denominator_n=len(sub),covered_n=n,covered_pct=100*n/len(sub)))
cov=csv('coverage_by_year.csv',coverage)
red=[]
for year,sub in [('all_2019_2023',c)]+[(str(y),c[c.year.eq(y)]) for y in range(2019,2024)]:
    n=int(sub.crl_redated.sum());den=int(sub.anchor_level.eq(1).sum());check=int((sub.anchor_level.eq(1)&sub.crl_anchor.notna()).sum())
    red.append(dict(year=year,level1_n=den,crl_checked_n=check,redated_n=n,redated_pct=100*n/den if den else np.nan,redated_among_checked_pct=100*n/check if check else np.nan,**stats(sub.loc[sub.crl_redated,'redating_days'])))
csv('redating.csv',red)
cohort=ROOT/'processed_data/cohorts/cohort_84927.parquet'
unlocked=ds.dataset(cohort,format='parquet').to_table(filter=ds.field('year').isin([2019,2020,2021,2022]),columns=['pregnancy_id','year','delivery_ga_days']).to_pandas()
assert unlocked.year.le(2022).all()
dev=c[c.year.le(2022)].merge(unlocked[['pregnancy_id','delivery_ga_days']],on='pregnancy_id',validate='one_to_one')
comparisons=[]
for year,sub in [('all_2019_2022',dev)]+[(str(y),dev[dev.year.eq(y)]) for y in range(2019,2023)]:
    comparisons.append(dict(year=year,comparison='new_GA_minus_archived_GA_days',**stats((sub.archived_clock-sub.anchor_date).dt.days)))
    comparisons.append(dict(year=year,comparison='new_delivery_GA_minus_recorded_delivery_GA_days',**stats((sub.delivery_date-sub.anchor_date).dt.days-sub.delivery_ga_days)))
csv('clock_differences_dev_val.csv',comparisons)
early=int(c.s8_early_anchor_eligible.sum());pct=100*early/len(c);passed=pct>=80
guard={'early_anchor_n':early,'denominator_n':len(c),'early_anchor_pct':pct,'required_pct':80,'gate_passed':bool(passed),'next_action':'CONTINUE_REMAINING_S1' if passed else 'STOP_COVERAGE_BELOW_80','test_outcome_labels_read':False,'delivery_ga_year_filter':[2019,2020,2021,2022],'delivery_reverse_used':False,'remaining_S1_started':False}
(OUT/'gate.json').write_text(json.dumps(guard,ensure_ascii=False,indent=2),encoding='utf-8')
lines=['# S1 主时钟执行报告（v2）','',f'第一、二级共 {early:,}/{len(c):,} 次（{pct:.2f}%）；'+('达到80%门槛，按授权继续S1。' if passed else '**低于80%门槛，暂停；未启动S1其余任务。**'),'','## 实施定义','',
'第一级：产前病史最早有效LMP，其文书时间相对该LMP为0–97天。以最早合格CRL核对；CRL推算孕日<63天时绝对差>5天、63–97天时绝对差>7天改期。第二级：无早期LMP而有合格CRL，采用CRL锚点。第三级依次取最早入院LMP、最早EDD−280，标为回顾性。三级皆无者排除；完全不用分娩信息倒推。',
'合格CRL：单位明确为mm、可解析正数、报告不晚于分娩、报告时间与测量时间可用；剔除严格重复，同一孕次同日取中位数，知识时间为参与记录的最晚报告时间；在此基础上选择最早测量日。Robinson推算孕日及报告可用孕日均须为0–97天。未利用与分娩GA或旧时钟的一致性选择CRL。',
'Robinson：GA(天)=8.052×√CRL(mm)+23.73；四舍五入到最近整天（.5向上）用于日期锚定及阈值分段。未乘入其他版本的1.037修正。日期精度的超声报告无法支持日内可用性判断。',
'第一级即使未改期，只要用CRL作核对，最终决策已知时间取LMP文书与CRL报告的较晚者。保留所有知识时间及重定孕周后知识时间≥L14标记；按研究者决定，此标记不触发主分析排除。',
'','## 原始出处及与指南的区别','',
'ACOG/AIUM/SMFM Committee Opinion No.700 (2017), Methods for Estimating the Due Date，Table1支持早孕>5天/>7天改期阈值；其脚注明确孕周分段基于LMP。本实现按研究者指定使用CRL孕周划分阈值，因此应称“采用ACOG阈值的预设重建算法”，不能声称完全复刻ACOG临床定孕周。ART的临床定孕周还涉及胚胎日龄和移植日期；本算法未用移植日期，不代表ART金标准。',
'- [ACOG原始委员会意见](https://www.acog.org/clinical/clinical-guidance/committee-opinion/articles/2017/05/methods-for-estimating-the-due-date)',
'- [原始文件Table1存档副本（爱荷华大学）](https://www.healthcare.uiowa.edu/familymedicine/fpinfo/OB/OB2017/ACOG%20redating%20gestational%20age.pdf)',
'- [原始意见DOI](https://doi.org/10.1097/AOG.0000000000002046)',
'- [Robinson与Fleming原始论文1975](https://doi.org/10.1111/j.1471-0528.1975.tb00710.x)',
'- [LOINC11914-9公式及原始文献对应](https://loinc.org/11914-9/)',
'','## 逐年覆盖（分母为该年全队列）','','|年份|一级|二级|三级|无锚点|一级+二级|','|---|---|---|---|---|---|']
for year in ['all_2019_2023']+[str(y) for y in range(2019,2024)]:
    sub=cov[cov.year.eq(year)].set_index('level')
    lines.append('|'+year+'|'+'|'.join(f'{num(int(sub.loc[k,"covered_n"]))}（{sub.loc[k,"covered_pct"]:.2f}%）' if sub.loc[k,'covered_n']>=5 else '<5（比例抑制）' for k in [1,2,3,0,'1+2'])+'|')
lines+=['','## 改期及差异','','改期分母包括全部第一级；另报告有CRL可核对的第一级分母。redating.csv含逐年改期数、比例及有符号锚点位移（新锚点−原LMP）的均值、SD、中位数、P1/P10/P90/P99。clock_differences_dev_val.csv含2019–2022新旧时钟及记录分娩GA差异，正值表示新时钟孕周更大；不输出2023对应差异。',
'','## 敏感性人群及限制','','S8早知锚点敏感性人群预先固定为一级+二级。母体/胎儿时钟一致性仅限一级且未按CRL改期；仍需披露已用CRL核对带来的选择，不能当独立验证。回顾性三级不并入早知敏感性人群。',
'现队列条件于妊娠持续至至少20周，L14分析不是所有早孕妊娠的无条件风险。来源记录的妊娠关联继承既有队列窗口，因此本轮新时钟不能追溯消除原纳排及关联依赖。其余清洗与身份冲突排除尚未启动，时钟覆盖分母为原始84,927次。',
'','## 追溯与隐私','','逐孕锚点、级别、改期及文书时间只保存在local/clinical_clock_v2.parquet，不外传。聚合统计、代码与输入SHA256见本目录manifest.json。2023仅使用特征/时钟元数据，未读取分娩孕周或其他结局。无患者级记录、精确日期或标识符进入本报告与聚合表；小计数<5抑制。']
(OUT/'CLOCK_IMPLEMENTATION_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
for p in [candidate,dyn,cohort,Path(__file__),LOCAL]:sha(p)
for p in OUT.iterdir():
    if p.suffix in ['.csv','.md']:
        text=p.read_text('utf-8-sig')
        assert not re.search(r'\b(?:19|20)\d{2}[-/]\d{1,2}[-/]\d{1,2}\b',text)
        if p.suffix=='.csv':
            tab=pd.read_csv(p,dtype=str)
            for col in tab:
                if col.endswith('_n'):assert not pd.to_numeric(tab[col],errors='coerce').between(0,4).any()
        sha(p)
manifest={'execution_time':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),'runtime_seconds':time.perf_counter()-START,'source_and_output_sha256':HASHES,'raw_crl_records_n':raw_n,'privacy_check':'aggregate tables: no exact dates, IDs, small counts; local is not shareable','algorithm_boundary_assertions':'passed','access_guard':guard}
(OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
with (ROOT/'v025_supp/nc_stages/approvals.md').open('a',encoding='utf-8') as f:
    f.write('\n- 研究者批准三级早知时钟v2：产前早期LMP并按CRL阈值核对→早期CRL→回顾性入院LMP/EDD；不用分娩倒推；主分析不按锚点知识时间排除。一级+二级覆盖达到80%可继续S1，否则暂停。实施覆盖率'+f'{pct:.4f}%；状态：'+guard['next_action']+'；未批准S1完成或S2。\n')
print(json.dumps(guard,ensure_ascii=False),flush=True)
