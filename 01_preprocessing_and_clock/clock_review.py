"""S1-A intermediate decision only. No cleaning/training/2024 inventory.

All outputs stay in nc_stages. Raw identifiers/dates stay in local/ only.
2023 outcome labels (including delivery GA) are never materialized.
"""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import sys,os,json,hashlib,time,re
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow.dataset as ds
from openpyxl import load_workbook

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[5]
WORK=ROOT/'v025_supp/nc_stages';STAGE=WORK/'stages/S1';START=time.perf_counter();HASHES={}
for f in ['outputs','local','logs']:(STAGE/f).mkdir(parents=True,exist_ok=True)
def rel(p):return Path(p).relative_to(ROOT).as_posix()
def sha(p):
    p=Path(p);k=rel(p)
    if k not in HASHES:
        h=hashlib.sha256()
        with p.open('rb') as f:
            for b in iter(lambda:f.read(16*1024**2),b''):h.update(b)
        HASHES[k]=h.hexdigest()
    return HASHES[k]
def source(name):
    p=ROOT/name;sha(p);return p
def write(name,obj):
    p=STAGE/name
    assert STAGE in p.resolve().parents
    mode='w' if '--resume' in sys.argv and '/outputs/' in p.as_posix() else 'x'
    with p.open(mode,encoding='utf-8') as f:f.write(obj)
def js(name,x):write(name,json.dumps(x,ensure_ascii=False,indent=2))
def log(s):
    print(s,flush=True)
    with (STAGE/'logs/progress.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps({'execution_time':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),'message':s},ensure_ascii=False)+'\n')
def norm(s):return s.astype('string').str.normalize('NFKC').str.strip().str.replace(r'\.0$','',regex=True).replace({'':pd.NA,'nan':pd.NA,'None':pd.NA})
def dates(s):return pd.to_datetime(s,format='mixed',errors='coerce').dt.normalize()
def describe(a):
    a=pd.to_numeric(pd.Series(a),errors='coerce').dropna()
    if not len(a):return {k:np.nan for k in ['mean','sd','median','p10','p90','p1','p99','mae','within3_pct','within7_pct','above7_pct']}
    q=a.quantile([.01,.1,.5,.9,.99]);return dict(mean=a.mean(),sd=a.std(),median=q.loc[.5],p10=q.loc[.1],p90=q.loc[.9],p1=q.loc[.01],p99=q.loc[.99],mae=a.abs().mean(),within3_pct=100*a.abs().le(3).mean(),within7_pct=100*a.abs().le(7).mean(),above7_pct=100*a.abs().gt(7).mean())
TABLES=[]
def table(name,rows):
    d=pd.DataFrame(rows);assert not set(d)&{'pregnancy_id','patient_id','anchor_date','delivery_date'}
    # Only aggregate summaries leave local/. All frequencies0-4 suppressed.
    out=d.copy().astype(object)
    for col in d:
        if col.endswith('_n'):
            v=pd.to_numeric(d[col],errors='coerce');mask=v.ge(0)&v.lt(5);out.loc[mask,col]='<5'
            stem=col[:-2]
            for p in [stem+'_pct',stem+'_rate']:
                if p in out:out.loc[mask,p]='suppressed'
    if 'valid_n' in d:
        n=pd.to_numeric(d.valid_n,errors='coerce')
        for col in ['mean','sd','median','p10','p90','mae','within3_pct','within7_pct','above7_pct']:
            if col in out:out.loc[n.lt(20),col]='suppressed'
        for col in ['p1','p99']:
            if col in out:out.loc[n.lt(100),col]='suppressed'
    with (STAGE/'outputs'/name).open('w' if '--resume' in sys.argv else 'x',encoding='utf-8-sig',newline='') as f:out.to_csv(f,index=False,float_format='%.6g')
    TABLES.append(name);return d
def unique_map(frame,key,value):
    z=frame[[key,value]].dropna().drop_duplicates();bad=set(z.loc[z[key].duplicated(False),key]);return z.loc[~z[key].isin(bad)].set_index(key)[value].to_dict(),bad

def main():
    assert not (STAGE/'CLOCK_DECISION_REQUEST.md').exists(),'Clock review already submitted; awaiting explicit decision.'
    # S0 approval is only appended here; the previous work root remains read-only.
    ap=WORK/'approvals.md'
    if not ap.exists():
        with ap.open('x',encoding='utf-8') as f:f.write('# 本方案审批记录（仅追加）\n\n工作根目录：v025_supp/nc_stages。旧S0产物保留原址，只读引用。\n')
        with ap.open('a',encoding='utf-8') as f:f.write(f'\n- 阶段S0；审批包v1；研究者原话：“批准 S0，进入 S1。”；记录时间：{datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()}。S0审批包路径：v025_supp/stages/S0/APPROVAL_REQUEST.md；SHA256：{sha(ROOT/"v025_supp/stages/S0/APPROVAL_REQUEST.md")}。\n- S1补充约束：先只做时钟分析，提交中途报告后暂停等待确认；原始导出只读获准；2023患者级结局仍锁定；2024仅可做后续获准的可用性盘点；S3在资源确认前不启动。\n')
    cohort_path=source('processed_data/cohorts/cohort_84927.parquet')
    c=pd.read_parquet(cohort_path,columns=['pregnancy_id','patient_id','year','split','pregnancy_start_date','delivery_date']).reset_index(drop=True)
    assert len(c)==c.pregnancy_id.nunique()==84927
    c['pregnancy_start_date']=dates(c.pregnancy_start_date);c['delivery_date']=dates(c.delivery_date)
    assert c.year.between(2019,2023).all()
    # Mandatory year pushdown before ANY outcome-column conversion/materialization.
    unlocked=ds.dataset(cohort_path,format='parquet').to_table(filter=ds.field('year').isin([2019,2020,2021,2022]),columns=['pregnancy_id','year','delivery_ga_days']).to_pandas()
    assert unlocked.year.between(2019,2022).all() and not unlocked.pregnancy_id.isin(c.loc[c.year.eq(2023),'pregnancy_id']).any()
    ga=unlocked.set_index('pregnancy_id').delivery_ga_days.reindex(c.pregnancy_id)
    ga.index=c.index;assert ga[c.year.eq(2023)].isna().all()
    log('Metadata and development/validation-only delivery GA loaded; test labels remain locked.')
    # Read only identity and dating columns, not diagnoses or obstetric outcomes.
    admission_path=source('数据/入院录/入院录.csv')
    a=pd.read_csv(admission_path,encoding='gb18030',dtype=str,usecols=['id','住院号','患者住院号','门诊号','病历时间','末次月经','预产期'])
    for col in ['id','住院号','患者住院号','门诊号']:a[col]=norm(a[col])
    idmap,idbad=unique_map(a,'id','住院号')
    pairs=pd.concat([a[[x,'住院号']].rename(columns={x:'alias','住院号':'patient'}) for x in ['患者住院号','门诊号']],ignore_index=True)
    pairs=pd.concat([pairs,pd.DataFrame({'alias':a['住院号'],'patient':a['住院号']})],ignore_index=True)
    aliases,aliasbad=unique_map(pairs,'alias','patient')
    a['patient_id']=a.id.map(idmap).fillna(a['住院号'].map(aliases));a['_source_row']=np.arange(len(a))+2;a['observed_at']=dates(a['病历时间'])
    # One pass through prenatal metadata; no diagnosis, birth-weight or outcome access.
    prenatal_path=source('数据/产前病史记录/产前病史记录.xlsx')
    w=load_workbook(prenatal_path,read_only=True,data_only=True);it=w.worksheets[0].iter_rows(values_only=True);head=list(next(it))
    wanted=['患者住院号','门诊号','病历时间','首次登记','末次月经'];positions=[head.index(x) for x in wanted]
    p=pd.DataFrame([[i]+[row[j] if j<len(row) else None for j in positions] for i,row in enumerate(it,2)],columns=['_source_row']+wanted);w.close()
    for col in ['患者住院号','门诊号']:p[col]=norm(p[col])
    by_stay=p['患者住院号'].map(aliases);by_clinic=p['门诊号'].map(aliases);identity_conflict=by_stay.notna()&by_clinic.notna()&by_stay.ne(by_clinic).fillna(False)
    p['patient_id']=by_stay.fillna(by_clinic).mask(identity_conflict);p['observed_at']=dates(p['病历时间'])
    # First-registration is retained as metadata but NEVER used to backdate LMP knowledge.
    p['first_registration_at']=dates(p['首次登记'])
    assignment=[]
    def link(d,label):
        z=d.merge(c[['pregnancy_id','patient_id','pregnancy_start_date','delivery_date']],on='patient_id',how='inner')
        z=z[z.observed_at.between(z.pregnancy_start_date,z.delivery_date)].copy()
        multi=z.groupby('_source_row').pregnancy_id.nunique();amb=multi[multi.gt(1)].index
        assignment.append(dict(source=label,source_rows_n=len(d),linked_rows_n=len(z),ambiguous_rows_n=len(amb),dated_source_rows_n=int(d.observed_at.notna().sum())))
        return z[~z._source_row.isin(amb)].copy()
    al=link(a,'admission');pl=link(p,'prenatal')
    local=c[['pregnancy_id','patient_id','year','split','pregnancy_start_date','delivery_date']].copy()
    lineage=[];quality=[]
    def candidate(z,col,name,kind):
        z=z.copy();raw=dates(z[col]);anchor=raw if kind=='LMP' else raw-pd.Timedelta(days=280)
        implied=(z.observed_at-anchor).dt.days
        valid=anchor.notna()&implied.between(0,315)
        z['_anchor']=anchor;validrows=z[valid].sort_values(['observed_at','_source_row'],kind='stable')
        first=validrows.drop_duplicates('pregnancy_id').set_index('pregnancy_id')
        conflicts=validrows.groupby('pregnancy_id')._anchor.nunique().gt(1)
        local[name]=local.pregnancy_id.map(first._anchor)
        local[name+'_known_at']=local.pregnancy_id.map(first.observed_at)
        local[name+'_source_row']=local.pregnancy_id.map(first._source_row)
        local[name+'_conflict']=local.pregnancy_id.map(conflicts).fillna(False).astype(bool)
        quality.append(dict(candidate=name,parsed_record_n=int(raw.notna().sum()),eligible_record_n=int(valid.sum()),incompatible_record_n=int((raw.notna()&~valid).sum()),conflicting_pregnancies_n=int(conflicts.sum()),rule='earliest documented parseable date; documentation GA0..315; no delivery-GA filtering'))
        lineage.append(dict(candidate=name,source='数据/产前病史记录/产前病史记录.xlsx' if name.startswith('prenatal') else '数据/入院录/入院录.csv',raw_field=col,knowledge_time='病历时间; never backdated to 首次登记',anchor_logic='raw LMP' if kind=='LMP' else 'raw EDD minus280 days'))
    candidate(pl,'末次月经','prenatal_lmp','LMP');candidate(al,'末次月经','admission_lmp','LMP');candidate(al,'预产期','admission_edd','EDD')
    local['delivery_reverse']=c.delivery_date-pd.to_timedelta(ga,unit='D');local['delivery_reverse_known_at']=c.delivery_date.where(ga.notna())
    local['archived_clock']=c.pregnancy_start_date
    # Recovery of exact source matches: types can overlap and do not establish historical selection.
    matchcols=[]
    for name in ['prenatal_lmp','admission_lmp','admission_edd','delivery_reverse']:
        key='archive_matches_'+name;local[key]=local[name].eq(local.archived_clock)&local[name].notna();matchcols.append(key)
    local['archive_source_match_count']=local[matchcols].sum(axis=1)
    # Proposed primary choice has NO delivery-information fallback.
    local['proposed_anchor']=pd.NaT;local['proposed_anchor_known_at']=pd.NaT;local['proposed_anchor_type']='UNKNOWN'
    for name in ['prenatal_lmp','admission_lmp','admission_edd']:
        use=local.proposed_anchor.isna()&local[name].notna();local.loc[use,'proposed_anchor']=local.loc[use,name];local.loc[use,'proposed_anchor_known_at']=local.loc[use,name+'_known_at'];local.loc[use,'proposed_anchor_type']=name
    # Separate early-knowledge alternative: select the chronologically earliest documented dating record.
    times=local[[n+'_known_at' for n in ['prenatal_lmp','admission_lmp','admission_edd']]]
    local['earliest_known_anchor']=pd.NaT;local['earliest_known_at']=pd.NaT;local['earliest_known_type']='UNKNOWN'
    best=times.min(axis=1)
    for name in ['prenatal_lmp','admission_lmp','admission_edd']:
        use=local.earliest_known_anchor.isna()&local[name+'_known_at'].eq(best)&local[name].notna();local.loc[use,'earliest_known_anchor']=local.loc[use,name];local.loc[use,'earliest_known_at']=local.loc[use,name+'_known_at'];local.loc[use,'earliest_known_type']=name
    cand=['prenatal_lmp','admission_lmp','admission_edd','delivery_reverse','archived_clock','proposed_anchor','earliest_known_anchor']
    coverage=[]
    for name in cand:
        for group,mask in [('all_2019_2023',np.ones(len(c),bool)),('development_2019_2021',c.year.le(2021).to_numpy()),('validation_2022',c.year.eq(2022).to_numpy()),('locked_2023_features_only',c.year.eq(2023).to_numpy())]:
            allowed=np.asarray(mask)&(c.year.le(2022).to_numpy() if name=='delivery_reverse' else True);known=local[name].notna()&allowed
            d=dict(candidate=name,group=group,denominator_n=int(np.sum(allowed)),covered_n=int(known.sum()),covered_pct=100*known.sum()/np.sum(allowed) if np.sum(allowed) else np.nan,status='NOT_READ_TEST_LABELS' if name=='delivery_reverse' and group.startswith('locked') else 'dating metadata only')
            kt=name+'_known_at'
            if name=='earliest_known_anchor':kt='earliest_known_at'
            if kt in local:
                known_ga=(local[kt]-local[name]).dt.days
                for lm in [14,20,24]:
                    before=known&known_ga.ge(0)&known_ga.lt(lm*7);d[f'before_L{lm}_n']=int(before.sum());d[f'before_L{lm}_pct']=100*before.sum()/np.sum(allowed) if np.sum(allowed) else np.nan
            coverage.append(d)
    table('clock_coverage.csv',coverage);table('source_quality.csv',quality);table('source_assignment.csv',assignment);table('candidate_definitions.csv',lineage)
    # CRL is feature-only. Use common biological-CRL range rather than conditioning
    # on any candidate clock; one earliest CRL per pregnancy, all schemes paired.
    pieces=[];lp=source('processed_data/cohorts/dynamic52_84927_long.parquet')
    for batch in pq.ParquetFile(lp).iter_batches(batch_size=300000,columns=['pregnancy_id','feature_id','standard_value','event_time','count_in_default_view','available_after_delivery','time_basis']):
        d=batch.to_pandas();d=d[d.feature_id.eq('L1_crl')&d.count_in_default_view&~d.available_after_delivery&d.standard_value.gt(0)].copy()
        if len(d):
            d['robinson_days']=8.052*np.sqrt(d.standard_value)+23.73;d=d[d.robinson_days.ge(49)&d.robinson_days.lt(105)];pieces.append(d)
    crl=pd.concat(pieces,ignore_index=True).sort_values(['event_time','standard_value']).drop_duplicates('pregnancy_id')
    crl=crl.set_index('pregnancy_id').reindex(c.pregnancy_id).reset_index();crl.index=c.index
    assert local.loc[c.year.eq(2023),'delivery_reverse'].isna().all()
    valmask=c.year.le(2022)&crl.robinson_days.notna();test_featuremask=c.year.eq(2023)&crl.robinson_days.notna()
    agreement=[];errors={}
    for name in cand:
        calc=(dates(crl.event_time)-local[name]).dt.days
        errors[name]=calc-crl.robinson_days
        for group,base in [('development_2019_2021',c.year.le(2021)),('validation_2022',c.year.eq(2022)),('combined_2019_2022',c.year.le(2022))]:
            mask=base&local[name].notna()&crl.robinson_days.notna();e=errors[name][mask]
            agreement.append(dict(candidate=name,group=group,valid_n=len(e),**describe(e),sign='calendar GA minus CRL Robinson GA (days)',sampling='same CRL-based49..104-day eligibility; earliest CRL per pregnancy; own coverage denominator'))
    table('crl_agreement.csv',agreement)
    common=valmask&local[['prenatal_lmp','admission_lmp','admission_edd','delivery_reverse']].notna().all(axis=1)
    table('crl_common_subset.csv',[dict(candidate=name,valid_n=int(common.sum()),**describe(errors[name][common]),sign='calendar GA minus CRL GA; identical cases') for name in cand])
    # Delivery GA comparisons are strictly development+validation only.
    delivery=[]
    for name in cand:
        predicted=(c.delivery_date-local[name]).dt.days;difference=predicted-ga;mask=c.year.le(2022)&local[name].notna()&ga.notna()
        delivery.append(dict(candidate=name,valid_n=int(mask.sum()),**describe(difference[mask]),different_n=int(difference[mask].ne(0).sum()),absolute_gt7_n=int(difference[mask].abs().gt(7).sum()),sign='calendar pregnancy duration minus recorded delivery GA;2019-2022 only',caution='zero by construction; NOT independent validation' if name=='delivery_reverse' else 'recorded delivery GA is not ground truth dating'))
    table('delivery_ga_agreement_dev_val.csv',delivery)
    # Count no-antepartum-source cases; do not reveal any test delivery GA.
    missing=local[['prenatal_lmp','admission_lmp','admission_edd']].isna().all(axis=1)
    counts=[]
    for group,mask in [('all_2019_2023',np.ones(len(c),bool)),('combined_2019_2022',c.year.le(2022).to_numpy()),('locked_2023',c.year.eq(2023).to_numpy())]:
        mask=np.asarray(mask);counts.append(dict(group=group,denominator_n=int(mask.sum()),no_dated_LMP_EDD_n=int((missing&mask).sum()),no_dated_LMP_EDD_pct=100*(missing&mask).sum()/mask.sum(),confirmed_delivery_only_n=int((missing&mask&ga.notna()).sum()) if group!='locked_2023' else np.nan,status='test delivery-only origin not inspected' if group=='locked_2023' else 'absence means missing in searched uniquely assigned sources; not proof hospital lacked early dating'))
    table('fallback_need.csv',counts)
    recovery=[]
    for name in matchcols:
        recovery.append(dict(source_match=name,matching_n=int(local[name].sum()),matching_pct=100*local[name].mean(),scope='delivery reverse match only assessed2019-2022' if 'delivery_reverse' in name else 'all years; exact date match is not proof of source selection'))
    table('archived_source_match.csv',recovery)
    table('proposed_anchor_types.csv',[dict(anchor_type=k,pregnancies_n=int(v)) for k,v in local.proposed_anchor_type.value_counts().items()])
    # Preserve unresolved per-pregnancy options, not an approved final clock.
    local['anchor_decision_status']='CANDIDATES_ONLY_NOT_APPROVED'
    private=STAGE/'local/clock_candidates.parquet';assert not private.exists();local.to_parquet(private,index=False,compression='zstd')
    js('outputs/access_guard.json',{'stage':'S1-A_CLOCK_ONLY','input_cohort_columns':['pregnancy_id','patient_id','year','split','pregnancy_start_date','delivery_date'],'delivery_ga_reader_filter':'year in2019,2020,2021,2022 pushdown before pandas','test_delivery_ga_rows_materialized':False,'test_outcome_labels_read':False,'test_clinical_metrics_computed':False,'test_crl_comparison_reported':False,'2024_inventory_started':False,'other_S1_tasks_started':False,'patient_level_files':'local/ only; do not upload','local_anchor_decision':'pending researcher confirmation'})
    report(c,local,coverage,agreement,delivery,counts,common)
    sha(Path(__file__))
    js('outputs/clock_run_manifest.json',{'stage':'S1-A','status':'AWAITING_CLOCK_CONFIRMATION','runtime_seconds':time.perf_counter()-START,'source_hashes':HASHES,'candidate_clock_not_locked':True,'raw_data_unchanged':True,'script_sha256':sha(Path(__file__)),'private_candidate_parquet_sha256':sha(private),'tables':TABLES,'scope':'clock analysis only; no S1 data-cleaning or2024 inventory'})
    finish(c)
    log('Clock intermediate report completed. STOP: waiting for clock decision; remaining S1 not started.')

def fmt(x,d=2):
    if pd.isna(x):return '未评估'
    return f'{float(x):.{d}f}'
def safe_n(n):return '<5' if 0<=int(n)<5 else str(int(n))
def report(c,local,coverage,agreement,delivery,counts,common):
    cov=pd.DataFrame(coverage);crl=pd.DataFrame(agreement);dga=pd.DataFrame(delivery)
    allcov=cov[cov.group.eq('all_2019_2023')].set_index('candidate');cr=crl[crl.group.eq('combined_2019_2022')].set_index('candidate');dg=dga.set_index('candidate')
    names={'prenatal_lmp':'产前病史最早记录LMP','admission_lmp':'入院录最早记录LMP','admission_edd':'入院录最早EDD−280','delivery_reverse':'分娩日期−记录GA（仅开发/验证）','archived_clock':'现归档混合时钟（参照）','proposed_anchor':'候选：产前LMP→入院LMP→EDD','earliest_known_anchor':'候选：最早文书记录优先'}
    lines=['# S1-A 孕周时钟中途报告（v1）','','本阶段只比较时钟候选，未锁定最终时钟，未开始S1其余任务、2024盘点、标准化或建模。','',
    '## 访问范围与选择原则','','覆盖率统计使用84,927次妊娠的日期/来源元数据；与分娩孕周、CRL的质量比较仅在2019–2022年开展。2023患者级分娩孕周及其他结局未读取，2023不做CRL方案比较。既往历史结果的可见性不会被本轮锁定机制追溯消除。',
    '候选日期只取妊娠窗口内唯一归属、病历时间可用的来源记录。LMP或EDD−280须使记录时孕日落在0–315天；不使用结局孕周筛选或挑选“最吻合”的来源。每来源取最早有效记录，保留同来源多值冲突；首次登记日期不用于把较晚文书中的LMP信息回填为早已知。',
    '## 候选方案与比较','','CRL使用已明确单位为mm的规范值；以CRL公式估计孕日49–104天形成公共生物测量范围，每孕次取最早一次。公式沿用既有审计：GA=8.052×√CRL+23.73。其一致性是质量证据，不是CRL临床改期或真实孕周的金标准。','',
    '| 方案 | 有锚点数/分母 | 覆盖率% | CRL可比数 | CRL差均值/SD（天） | CRL差中位数（天） | MAE（天） | 绝对差≤7天% | 与记录分娩GA差中位数/ P1–P99（天） |',
    '|---|---|---|---|---|---|---|---|---|']
    for key,title in names.items():
        a=allcov.loc[key];b=cr.loc[key];d=dg.loc[key]
        lines.append(f'| {title} | {safe_n(a.covered_n)}/{safe_n(a.denominator_n)} | {fmt(a.covered_pct)} | {safe_n(b.valid_n)} | {fmt(b["mean"])} / {fmt(b.sd)} | {fmt(b["median"])} | {fmt(b.mae)} | {fmt(b.within7_pct)} | {fmt(d["median"])} / {fmt(d.p1)}–{fmt(d.p99)} |')
    lines+=['','分娩倒推方案的分娩GA差为定义上的零，不是准确性优势；其全队列行仅以2019–2022为分母，2023完全未评估。表中不同单来源方案的CRL可比人群不同，不能仅按各自MAE排序决定优劣。',
    f'同一完整来源交集（2019–2022）为{safe_n(common.sum())}次，配对结果见crl_common_subset.csv；分开发年份与验证年份的结果、P1/P99及绝对差阈值见crl_agreement.csv。未报告观察最小/最大值。',
    '','## 知识时间与倒推需求','',
    '| 方案 | 文书已知时间在L14前：数（%） | L20前：数（%） | L24前：数（%） |',
    '|---|---|---|---|']
    for name in ['prenatal_lmp','admission_lmp','admission_edd','proposed_anchor','earliest_known_anchor']:
        a=allcov.loc[name];lines.append('| '+names[name]+' | '+' | '.join(f'{safe_n(a[f"before_L{lm}_n"])} ({fmt(a[f"before_L{lm}_pct"])})' for lm in [14,20,24])+' |')
    lines+=['','“有LMP/EDD”与“landmark时已记录该锚点”不同；晚孕入院高覆盖不能证明L14已知定孕周。若使用晚记录锚点重建早孕时钟，必须标为回顾性时钟，并另做早知锚点/严格敏感性分析。','',
    '| 范围 | 未找到有效且有日期LMP/EDD的妊娠数 | 仅在已解锁年份可确认分娩倒推信息数 |',
    '|---|---|---|']
    for r in counts:lines.append(f'| {r["group"]} | {safe_n(r["no_dated_LMP_EDD_n"])} | {safe_n(r["confirmed_delivery_only_n"])} |' if pd.notna(r['confirmed_delivery_only_n']) else f'| {r["group"]} | {safe_n(r["no_dated_LMP_EDD_n"])} | 未读取2023结局，无法确认 |')
    lines+=['','缺失范围限于本次已检索的产前病史及入院录，不证明医院没有更早的定孕周记录；现归档提供起始日期，但没有逐次来源类型标记，精确日期匹配仅作为来源恢复线索，不能强制认定实际历史来源。','',
    '## 推荐与需要确认的取舍','',
    '**推荐：主时钟采用“产前病史最早有效LMP → 入院录最早有效LMP → 最早有效EDD减280天”，不以分娩信息倒推补主分析锚点。** 所有来源、文书已知时间、多值冲突和未知均逐孕保留。该建议基于来源及知识时间优先，不按记录分娩GA误差择优。',
    '主分析是否还要求该锚点在对应landmark前已记录，必须由研究者明确选择。推荐要求早知；来源仅在晚孕出现者可保留为回顾性/敏感性人群，不混同为前瞻可用。若早知记录规模不足，可预先将晚记稳定LMP可知性作为额外假设，但论文须披露，不能无条件回填。',
    '对早知人群，若早期入院LMP早于后续产前LMP，严格“产前来源优先”可能选择较晚知识时间。备选“最早文书记录优先”在相同日期按产前LMP、入院LMP、EDD排序，能避免此类推迟，但来源可靠性需权衡；其覆盖与CRL结果已并列呈现。',
    '分娩倒推建议仅在2019–2022中作时钟敏感性参照；不作为早孕主输入时间的默认补齐。2023/2024的对应结局字段维持S6锁，主时钟确定后也不会因此自动解锁。',
    '','## 需要您的明确决定','',
    '1. 是否确认上述“产前LMP→入院LMP→EDD、不用分娩倒推补主分析”的主时钟？还是选择“最早文书记录优先”？',
    '2. 主分析是否要求锚点文书时间早于各landmark（推荐）？若不要求，请明确批准晚记LMP/EDD视为早已知这一额外假设。',
    '3. 无可靠LMP/EDD者是否排除主分析、仅保留回顾性敏感性人群（推荐）？本次未进行这些排除。',
    '','## 交付与暂停范围','',
    'outputs包含全部聚合CSV及访问保护记录；local/clock_candidates.parquet仅本地，保存逐孕候选锚点、文书时间、类型及冲突，尚未锁定或替换原时钟。**local不得外传。** 所有文件哈希见outputs/output_manifest.csv；原始来源与脚本哈希见clock_run_manifest.json。',
    '本中途报告不是S1全部任务完成审批。收到时钟确认前，不开展其余清洗、2024盘点、标签构建、训练包或算力测量；您指定L4、RTX PRO 6000、A10040GB将在获准继续S1时规划，具体RTX PRO 6000型号届时核实。',
    '队列仍条件于妊娠持续至至少20周；时钟选择不会消除L14人群的这一选择条件。被排除妊娠数量属于后续S1任务，此时未启动。']
    write('CLOCK_DECISION_REQUEST.md','\n\n'.join(lines)+'\n')

def finish(c):
    # Actual full-key comparison, not just a fixed prefix heuristic.
    ids=set(c.pregnancy_id.astype(str))|set(c.patient_id.astype(str));issues=[]
    for p in list((STAGE/'outputs').glob('*'))+[STAGE/'CLOCK_DECISION_REQUEST.md']:
        if not p.is_file():continue
        text=p.read_text('utf-8-sig')
        if re.search(r'\b(?:19|20)\d{2}[-/]\d{1,2}[-/]\d{1,2}\b',text):issues.append(p.name+': precise date')
        words=set(re.findall(r'[A-Za-z0-9_]+',text));hit={x for x in words&ids if not x.isdigit()}
        if hit:issues.append(p.name+': identifier token (values not logged)')
        if p.suffix=='.csv':
            d=pd.read_csv(p,dtype=str,keep_default_na=False)
            assert not set(d)&{'pregnancy_id','patient_id','delivery_date','anchor_date'}
            for col in d:
                if col.endswith('_n'):
                    v=pd.to_numeric(d[col],errors='coerce')
                    if v.between(0,4).any():issues.append(p.name+': small count '+col)
    assert not issues,issues
    js('outputs/privacy_check.json',{'passed':True,'scope':'outputs and intermediate Markdown; local explicitly excluded from sharing','methods':['full structured identifier token check','no exact calendar dates','no patient-key columns','counts0-4 suppressed','continuous P1/P99 instead of extrema'],'local_is_patient_level':True})
    out=[]
    for p in sorted(STAGE.rglob('*')):
        if p.is_file():out.append(dict(path=rel(p),sha256=sha(p),bytes=p.stat().st_size,access='LOCAL_ONLY' if 'local' in p.relative_to(STAGE).parts else 'AGGREGATE_OR_CODE'))
    # Output manifest itself has no self-referential checksum.
    with (STAGE/'outputs/output_manifest.csv').open('x',encoding='utf-8-sig',newline='') as f:pd.DataFrame(out).to_csv(f,index=False)
    with (WORK/'approvals.md').open('a',encoding='utf-8') as f:f.write(f'\n- S1-A时钟中途报告v1已提交；等待明确时钟确认；时间：{datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()}。未批准S1完成，未进入S2。\n')

if __name__=='__main__':main()
