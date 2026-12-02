"""Exact-byte S2 revision acceptance and privacy checks; no model/test access."""
from s2_common import *
V2=OUT/'v2';checks={}
old_manifest=pd.read_csv(S2/'logs/S2_output_manifest.csv')
for row in old_manifest.itertuples(index=False):
    p=S2/row.path
    assert p.is_file() and sha(p)==row.sha256,('S2_v1_changed',row.path)
checks['all_S2_v1_manifest_files_unchanged']='PASS'
m=json.loads((PACK/'manifest.json').read_text('utf-8'))
for item in m['files']:assert sha(PACK/item['file'])==item['sha256']
checks['S1_canonical_train_pack_unchanged']='PASS'
b=(S2/'protocol_v1.md').read_text('utf-8');v=(S2/'protocol_v2.md').read_text('utf-8')
def section(t,a,z):return t[t.index(a):t.index(z)]
assert section(b,'## 3.','## 4.')==section(v,'## 3.','## 4.')
assert section(b,'H1：L14','H4：L14')==section(v,'H1：L14','H4：L14')
for p in b.split('\n\n'):
    if p.startswith(('所有概率任务报告','在2023仅一次锁定','H3是预测信息分解')):assert p in v
checks['clinical_and_growth_definitions_H1_H2_statistics_verbatim']='PASS'
for phrase in ['70%不作为硬门槛','上限30epoch' ,'连续5个epoch','pinball loss','CLS-only','历史mean-only','临床风险因素+早孕糖代谢LR','新增S8仅L14六项核心检验','S4 U=774×ceil(1.5×E_conv)','全部数据比例','不早停']:
    assert phrase in v,phrase
assert '主分析每臂冻结CLS表征' not in v and 'S3仅1个A3大模型种子1101、1epoch' not in v
checks['all_user_amendments_present']='PASS'
design=json.loads((V2/'pretraining_design.json').read_text('utf-8'))
assert design['S3_max_epochs']==30 and design['S3_patience']==5
assert design['representation']=='concat_CLS_history_mean' and design['S4_equal_updates_across_data_fractions']
assert design['epochs'] is None and design['steps_full_development'] is None
assert design['test_years']==[2023] and design['never_analyze_years']==[2024]
for p in V2.glob('*.csv'):
    d=pd.read_csv(p,dtype=str,keep_default_na=False)
    assert not set(d.columns)&{'pregnancy_id','patient_id','pregnancy_seq','mother_seq','raw_value','delivery_date','anchor_date'}
    for col in [x for x in d if x.endswith('_n')]:
        assert all(x in ['<5','NA',''] or float(x)>=5 for x in d[col]),(p.name,col)
checks['aggregate_privacy']='PASS'
bud=pd.read_csv(V2/'gpu_budget_scenarios.csv')
assert set(bud[bud.stage.eq('S4')].runs)=={25,45}
assert (bud.high_gpu_hours>=bud.low_gpu_hours).all()
for row in bud[bud.stage.eq('S4')].itertuples():
    assert row.optimizer_updates==774*int(np.ceil(1.5*row.convergence_epoch_scenario))
checks['budget_formulas_and_grid_cardinality']='PASS'
cov=pd.read_csv(V2/'tpoab_coverage_attribution.csv',dtype=str)
a=cov[cov.group.eq('all_2019_2022')].set_index('definition')
assert int(a.loc['raw_report_available_before_L14','pregnancies_n'])==56725
assert int(a.loc['frozen_usable_numeric_daily_median','pregnancies_n'])==11306
assert 56725-11306==int(a.loc['gap_no_usable_value','pregnancies_n'])
assert int(a.loc['gap_with_lower_censored_recognized_unit','pregnancies_n'])+11306==19837
checks['TPOAb_common_denominator_and_nonadditive_attribution']='PASS'
pm=json.loads((V2/'protocol_manifest.json').read_text('utf-8'))
assert pm['protocol_v2_sha256']==sha(S2/'protocol_v2.md')
assert pm['approval_v2_sha256']==sha(S2/'APPROVAL_REQUEST_v2.md')
assert pm['label_bundle_manifest_sha256']==sha(OUT/'label_bundle_manifest.json')
bundle=json.loads((OUT/'label_bundle_manifest.json').read_text('utf-8'))
assert bundle['output_labels_sha256']==sha(LOCAL/'labels_2019_2022_s2_v1.parquet')
for n,h in bundle['clinical_code'].items():assert sha((S2/'scripts'/n) if (S2/'scripts'/n).exists() else (S1/'scripts'/n))==h
assert sha(S2/'scripts/growth_rules_s2_v1.py')==bundle['growth_code_sha256']
checks['protocol_manifest_and_approved_label_bundle_unchanged']='PASS'
readability='''# S2 v2精确候选自审

本次为自审，未声称独立外部评审。逐段核对修订条款→配置→算力→审批包：

- 覆盖表保持v1数值，第1节已由待选改成获批L14；S8新增完整核心组，不改变主分析人群。
- 第3节结局定义整节、H1/H2子串、H3及两段原统计方法逐字一致；标签文件及模块/参考表bundle SHA保持。
- 第5/6/7节分别定义同一拼接表征、S3收敛/诊断、主冻结线性探针，排除了依诊断结果重新选池化的解释。
- S3 e_best/e_stop区分，30轮未平台期不叫收敛；S4 U需S3审批确认；更新匹配与FLOPs近似分别说明。S4全数据及子集都补齐有效batch，避免尾批规则不一致。
- H4简化临床LR为确证性，糖代谢增强对照为探索性；新增对照未混入19项检验族。
- TPOAb用同人群/时钟比较；单位与低限原因重叠，29.451%为未重合并上界，不当作已修复覆盖率。
- 独立S1申请明确bit64、报告下限不一定LoD、精确数值loss mask、训练期参数与封存影响；未把S2批准误当S1变更批准。
- v1全部清单文件、S1 canonical包和S2标签哈希逐一核对；新汇总CSV无标识列/患者行/真实结果样例，计数低于5抑制。

仍待研究者确认S2 v2后冻结，并独立决定S1变更。未进入S3，未读取2023/2024封存数据。未进行任何科研训练。
'''
with (V2/'self_review.md').open('x',encoding='utf-8') as f:f.write(readability)
write_json(V2/'validation.json',{'created_at':stamp(),'checks':checks,'S2_v2_status':'AWAIT_CONFIRMATION_NOT_FROZEN','S1_change_executed':False,'test_pack_read':False,'S3_started':False,'label_bundle_manifest_sha256':sha(OUT/'label_bundle_manifest.json'),'S1_change_request_sha256':sha(S2/'S1_CHANGE_REQUEST_TPOAb_v1.md')})
files=[]
for p in list(V2.glob('*'))+[S2/'protocol_v2.md',S2/'APPROVAL_REQUEST_v2.md',S2/'S1_CHANGE_REQUEST_TPOAb_v1.md']+list((S2/'scripts').glob('*v2.py')):
    if p.is_file():files.append(dict(path=str(p.relative_to(S2)),sha256=sha(p),bytes=p.stat().st_size))
pd.DataFrame(files).to_csv(V2/'file_manifest.csv',index=False,encoding='utf-8-sig',mode='x')
approval=S2.parents[1]/'approvals.md'
with approval.open('a',encoding='utf-8') as f:
    f.write('\n- S2 v1研究者审阅决定：“批准 L14 为主要时点，L20、L24 为次要；不将 70% 作为硬门槛”；“批准简化临床风险因素LR作为H4确证性对照”。其余结局定义、H1/H2、统计与原敏感性获准保持。指定增加糖代谢强对照（探索性）、L14核心完整敏感性、S3最多30epoch/patience5收敛、S4按S3收敛确定并计算量匹配、统一CLS+历史mean。要求“请出 S2 v2，确认后冻结”；TPOAb仅解释/变更申请，不授权改S1。记录时间：'+stamp()+'。\n')
    f.write('- S2 v2审批包提交；时间：'+stamp()+'；protocol_v2.md SHA256：'+sha(S2/'protocol_v2.md')+'；APPROVAL_REQUEST_v2.md SHA256：'+sha(S2/'APPROVAL_REQUEST_v2.md')+'；S1_CHANGE_REQUEST_TPOAb_v1.md SHA256：'+sha(S2/'S1_CHANGE_REQUEST_TPOAb_v1.md')+'。状态：等待v2明确确认后冻结；S1变更未实施，S3未启动，测试封存未读取。\n')
print('S2 v2 acceptance PASS: v1/S1/labels unchanged, amendments consistent, aggregate privacy checked. Await confirmation; not frozen.')
