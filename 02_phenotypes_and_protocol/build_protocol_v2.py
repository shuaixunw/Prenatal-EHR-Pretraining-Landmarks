"""Produce S2 v2 alongside immutable v1; no training or label modification."""
from s2_common import *
V2=OUT/'v2'
def save(p,text):
    with p.open('x',encoding='utf-8') as f:f.write(text)
def md(d):
    return '| '+' | '.join(d.columns)+' |\n|'+ '|'.join(['---']*len(d.columns))+'|\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in d.itertuples(index=False,name=None))+'\n'
base=(S2/'protocol_v1.md').read_text('utf-8');text=base
changes=[]
def replace_paragraph(prefix,new):
    global text
    hits=[p for p in text.split('\n\n') if p.startswith(prefix)]
    assert len(hits)==1,(prefix,len(hits))
    old=hits[0];text=text.replace(old,new,1)
    changes.append({'paragraph_prefix':prefix,'old_sha256':hashlib.sha256(old.encode()).hexdigest(),'new_sha256':hashlib.sha256(new.encode()).hexdigest()})
text=text.replace('# S2 protocol_v1：母–胎轨迹预训练研究（待审批）','# S2 protocol_v2：母–胎轨迹预训练研究（修订待确认）',1)
replace_paragraph('**Landmark建议', '''**Landmark决定（研究者已批准）**：L14为主要早孕时点，L20/L24为次要；70%不作为硬门槛。L14核心组完整率62.662%、L16为66.584%、L20为73.165%，如实报告。L14全体任一数值61,836/67,357（91.803%）、平均28.91个指标。主分析保留缺失并按既定方案建模，不按六项齐全筛人；S8增加仅L14六项核心检验均已可用的妊娠分析。时点依据仅2019–2022资料，不以2023结局或可用率调整。''')
replace_paragraph('大模型8层', '''大模型8层/512隐藏/8头，FFN2048，dropout0.1；中6层/384/8头/FFN1536，小4层/256/8头/FFN1024。27静态+52动态+5特殊token；参数量须S3实际构造后计数，不把旧词表25,988,500参数写为新模型精确参数。所有臂共用编码器、数值/孕日/类型接口及目标头实例；不启用的头保留但不反传，以参数预算相同，仅损失权重变化。A0不占预训练更新，3初始化种子配对。所有冻结臂统一使用[CLS向量；历史token平均池化向量]拼接，维度为2d（大1024、中768、小512）。历史token定义为截至cutoff实际可用的静态及动态输入token，排除CLS、PAD、MASK、未来查询及未知静态占位；各token等权、不按指标先平均，明确频繁测量的影响。没有合格历史token时平均向量置零；CLS仍可编码缺失结构。平均使用查询解码前的历史编码状态，不能混入未来查询或真实未来值。拼接后逐维缩放仅开发年拟合。''')
replace_paragraph('各臂统一开发数据', '''各臂统一开发数据、前缀采样及有效batch64：每个训练数据遍历每妊娠一个前缀，截止孕日离散均匀采样[56,252]，输入仅含截止前已知信息。空历史保留静态/缺失表示，未发生未来目标者损失mask，不替换样本。AdamW lr1e-4、betas(0.9,0.999)、weight_decay0.01、clip_norm1、5% warmup后cosine；调度总步数对应各阶段获批预算。开发49,533人，每个全数据等效epoch为774更新。S3每轮末批按实际人数平均；S4在包括100%档的全部数据比例跨遍历边界续采并重排，统一补齐有效batch64，补采不跨训练子集；微batch由合成吞吐确定，全部臂一致。S3上限30epoch且按下文pinball规则停止；S4不再预设2epoch。S3报告最佳验证pinball所在e_best、实际停止e_stop及是否触发平台期；建议定义E_conv=e_best（须已连续5轮无改善确认），S4 U=774×ceil(1.5×E_conv)，在S3审批时确认具体U。若30轮未触发平台期，不宣称已收敛，也不自动获准S4。S4所有需训练臂、种子和数据比例跑满同一U，不早停；每774步保存/验证一次，按各臂自身2022目标选择检查点（平局较早），另报最后检查点。不能跨臂比较不同总损失大小来选“最好臂”。''')
replace_paragraph('数据量扩展A1/A3', '''数据量扩展A1/A3各10/25/50/100%开发妊娠，母亲成组、嵌套随机子集，主种子1101。各比例固定同一S4优化更新数U、有效batch、查询预算、验证时点和学习率步数调度，小子集耗尽后重新打乱循环；最后不足批次按固定规则补足有效batch，补采仅限该训练子集。记录唯一妊娠数、累计抽样次数、更新数及等效遍历数，不把重复抽样叫新增数据。小中模型各A1/A3全开发年种子1101，同U但FLOPs不同；大档与主试验共享。最低25次唯一预训练：主臂15次+额外数据档6次+小中4次；扩展/规模均3种子时45次。计算量匹配指同架构跨数据比例的相同更新/批量/目标查询数，仍记录实际FLOPs、有效目标数和GPU小时；目标缺失及填充可使实际计算量略有差别，不能把等步数说成逐位完全相同FLOPs。任何预算缩减先变更审批，不能看2023结果决定。''')
replace_paragraph('S3仅1个A3', '''S3采用A3大模型种子1101，开发年训练至pinball平台期，上限30epoch；仅以2022固定验证任务的A3 pinball loss连续5个epoch严格无下降为停止条件（min_delta=0，等值不算改善）。验证前缀/查询用独立种子5300一次生成后固定，不逐轮重采；每epoch报告训练/验证pinball、分位数损失、各目标有效数、学习率、耗时及完整曲线。选择最低验证pinball检查点，报告e_best、e_stop、平台期是否确认；训练NaN/发散须中途报告，不能当正常收敛。30epoch仍改善则标“预算内未确认收敛”，不以最后一轮冒充收敛；增加预算须另批。通过判断基于已确认平台期后的最佳检查点：L14→28/36周Hb/TG/AC，36周三项至少两项相对群体曲线MAE下降≥10%，且母亲配对bootstrap的MAE改善95%CI严格>0。每目标少于30名有观测母亲则不可判通过。只在2022判断，不读2023；不按MAE选择停止轮次。失败或未确认收敛由研究者决定后续，不能自动补训至通过。

S3表征诊断：对收敛后A3同时报告CLS-only、历史mean-only及已固定CLS+mean三种L2线性探针，在2019–2021用100%可判标签拟合，C沿用网格，以预设2022 val_tune选C、val_cal报告GDM/SGA/LGA AUROC/AUPRC/Brier和事件数。只用于确认表征具有可用信息，明确是验证集诊断、不作为论文结果；不按诊断结果改变已确定拼接方式、主要结局、H1/H2或通过判据，不读测试标签。''')
replace_paragraph('主分析每臂冻结CLS', '''主分析所有臂冻结[CLS；历史token平均池化]拼接表征+L2 LR；A0同样拼接随机编码向量，不能叫从头训练的充分下限，Scratch-FT另列次要。Summary-LR与Summary-XGBoost使用第4节相同信息；Static-LR补充。预训练固定全开发队列（A2可用全开发GA），下游标签1/5/10/25/100%，按结局分层、母亲成组抽样，5抽样种子[4101,4102,4103,4104,4105]，所有方法配对ID；100%五次ID完全重复，只计一次数据重复、保留分类器/预训练种子重复，不能伪称五个独立全标签子样本。记录每格真实阳性/阴性和母亲数，阳性<10或无两类则跳过。''')
replace_paragraph('指南可行性', '''H4确证性对照已批准命名为“简化临床风险因素LR”：age、landmark前BMI、parity、ART、糖尿病家族史，使用相同10%标签子集和验证调参。缺失BMI及其他连续变量用开发中位数+缺失指示，不能把缺失当低风险。该模型是临床风险因素适配，不称指南标准；完整NICE所需既往GDM/巨大儿/一级亲属资料不齐，其条目仅在来源与限制中说明。

新增探索性强对照“临床风险因素+早孕糖代谢LR”：在上述五项基础上加L14前HbA1c和有明确空腹记录时的FPG，各取测量孕日最晚且报告亦早于L14的值；不以OGTT0h或泛称葡萄糖补作空腹。两项各有缺失指示，数值缺失与主对照相同按开发中位数填补；若开发集中全缺失，固定零占位并保留缺失指示，不能从验证/测试估计填补值。沿用同一C网格、配对抽样、val_tune/val_cal和固定预算方案。与A3的比较列探索性、未校正P，明确不加入既定19项确证性检验族，不改变H1/H2。''')
text=text.replace('H4对照定义尚需下段批准，未批准不视为可确证检验。','H4确证性对照已获批准，采用下段明确命名的简化临床风险因素LR；新增糖代谢强对照仅探索性。',1)
prefix='S8：严格静态自身文书时间'
old=[p for p in text.split('\n\n') if p.startswith(prefix)][0]
replace_paragraph(prefix,old+'\n\n新增S8仅L14六项核心检验（Hb、PLT、ALT、Cr、HbA1c、TSH）均有可用数值的妊娠敏感性：测量和报告孕日均<98，不要求同日。全开发/验证共有42,207/67,357（62.662%）符合，不在S2读取2023成员。预训练保持全开发人群；下游训练、验证与评价均按相同基线可得性规则限制，重新配对抽样/拟合线性探针和临床基线，使用S5为该敏感性预先冻结的超参数与校准规则，标签不足按既定规则跳格。不能只选择结局阳性完整者，不能在看到2023亚组结果后调参；与主分析差异同时包含人群选择，不能解释为单纯模型效应。')
replace_paragraph('以下延用S1容量情景', '''重新估算采用A100有效吞吐60–200孕次/秒的未实测情景，S3/S4目标额外计算系数另计，验证按前向为训练成本1/3–1/2，任务启动/I/O固定0.05–0.15h。A3/A3+查询目标成本系数1.5–3，A1=1、A2=1.1、A4=1–1.3；小/中规模计算系数0.125/0.421875仅为层数×hidden²启发式。每个全数据等效epoch=774×64例优化样本，含17,824人验证，不使用2023长度/结果定预算。完整公式、25/45次任务数与假设见outputs/v2/gpu_budget_assumptions.json及gpu_budget_scenarios.csv。旧2epoch预算作废，不再据其判断全量训练可行性。

|S3实际运行epoch情景|A100 GPU小时（未实测）|
|---|---|
|5|0.63–4.21|
|10|1.21–8.27|
|20|2.36–16.39|
|30（上限）|3.52–24.50|

|已确认E_conv情景|S4全数据等效epoch预算|最低25次训练GPU小时|全部扩展3种子45次GPU小时|
|---|---|---|---|
|5|8|18.00–95.51|29.93–159.93|
|10|15|32.65–175.80|54.15–293.97|
|20|30|64.05–347.84|106.04–581.18|
|30（预算上界情景）|45|95.45–519.89|157.94–868.40|

注意S3按patience5最多30轮时，若e_best为30则尚不可能已完成后续5轮平台期；最后一行情景只是容量上界，不能授权未确认收敛时启动S4。实际S4预算以S3审批确认U为准。新增S3探针拟合主要CPU，编码含于缓存但总CPU墙钟无法可靠估计；S4缓存/传输、云排队、完整GestaCare、后续FT/S8完整网格另计。S5–S8旧范围不随本次放大直接延用，编码与训练成本将在S3吞吐实测后按实际清单更新；未开展测量。实际偏差>50%提交中途报告。''')
# Remove obsolete v1 multi-stage table, keeping all scientific/statistical sections.
start=text.index('|阶段|建议卡|GPU小时情景范围|')
end=text.index('\n\n## 10.',start)
text=text[:start]+text[end+2:]
replace_paragraph('本文件是S2可审阅提案', '''本文件为S2 v2，已纳入研究者对v1的决定及指定修改，等待研究者确认后冻结。L14保留缺失、简化临床风险因素LR、原临床结局/生长标准/H1/H2及统计方法均按本次批准保持；训练预算、池化和新增探索性/敏感性按本版修订。临床及生长标签仍为local/labels_2019_2022_s2_v1.parquet，未重生、未改变定义或哈希；S1包及v1全部保留，未替换canonical指针。TPOAb尚无S1变更批准，按现有严格数值层继续作为v2数据基线；其变更申请另列，不在本方案中悄然生效。S3预算须先云端工程实测，并在S3审批时确认S4 U；当前没有S3启动授权。''')
text=text.replace('协议自身SHA与时间见protocol_manifest.json','本版协议SHA与时间见outputs/v2/protocol_manifest.json',1)
text+='''

## 11. TPOAb覆盖差距与S1变更申请（未执行）

旧审计84.675%是全部84,927人、旧时钟的L14报告记录覆盖率，不是可用精确数值覆盖率，不能直接减去本轮67,357人的16.785%。本次以同一2019–2022人群和新时钟重算：报告记录56,725/67,357=84.215%，冻结可用数值11,306/67,357=16.785%，差45,419人。数据来自原始导出的逐条归档，按开发ID谓词过滤后才读入；没有读取测试标签或修改任何S1数据。

差额中42,989人（94.650%）至少有缺失/未识别单位的记录，22,835人（50.276%）至少有经保守格式归一可识别的低于限值记录，类别重叠。精确数值但单位不识别22,640人，精确数值但无单位16,964人，均不是补解析不等号就能解决。原单位U/ml与IU/ml不能仅靠字形或数值相近自动视为等同，检测平台/校准资料未找到。

明确单位的低于限值记录涉及可新增8,531名当前无有效数值的妊娠；与当前数值人群作并集为19,837/67,357=29.451%，只是未执行的覆盖上界，不是重建后数据：尚未重做全孕期同日中位数与最晚可用时间。即使批准该修复，仍不能宣称达到84.7%。进一步方案、标记位、损失mask与封存影响见S1_CHANGE_REQUEST_TPOAb_v1.md。研究者决定前不新增数值、不重估参数、不改封存包。
'''
text+='\n本版复现入口（各脚本禁止覆盖，复跑用独立运行目录）：scripts/audit_tpoab_v2.py、scripts/estimate_budget_v2.py、scripts/build_protocol_v2.py。前述v1标签流水线仅为既有数据溯源，本次未重跑或更改标签。\n'
# Assert exact locked endpoint definitions and statistical paragraphs are intact.
def section(s,a,b):return s[s.index(a):s.index(b)]
assert section(base,'## 3.','## 4.')==section(text,'## 3.','## 4.')
for p in [p for p in base.split('\n\n') if p.startswith(('所有概率任务报告','在2023仅一次锁定','H3是预测信息分解'))]:assert p in text
assert base[base.index('H1：L14'):base.index('H4：L14')]==text[text.index('H1：L14'):text.index('H4：L14')]
save(S2/'protocol_v2.md',text)
design=json.loads((OUT/'pretraining_design.json').read_text('utf-8'))
design.update({'status':'S2_V2_AWAIT_CONFIRMATION','main_landmark':14,'secondary_landmarks':[20,24],'core70_is_hard_threshold':False,'H4_comparator_status':'APPROVED_SIMPLIFIED_CLINICAL_RISK_LR','H4_exploratory_comparator':'clinical risk factors + preL14 HbA1c and explicit fasting glucose','representation':'concat_CLS_history_mean','representation_dimensions':{'large':1024,'medium':768,'small':512},'history_pool_mask':'available true static and dynamic tokens; excludes special/query/padding/unknown-static placeholders; zero if empty','epochs':None,'steps_full_development':None,'S3_max_epochs':30,'S3_early_stop_metric':'fixed_2022_A3_pinball_loss','S3_patience':5,'S3_min_delta':0,'S3_representation_diagnostics':['CLS_only','history_mean_only','concat_CLS_history_mean'],'S3_diagnostic_year':2022,'S4_optimizer_updates':'774*ceil(1.5*confirmed_best_epoch), number approved at S3 review','S4_equal_updates_across_data_fractions':True,'S4_early_stopping':False,'S8_additional_population':'all six L14 core numeric labs available','S1_TPOAb_change_status':'PROPOSED_NOT_APPLIED','label_bundle_manifest_sha256':sha(OUT/'label_bundle_manifest.json')})
write_json(V2/'pretraining_design.json',design)
save(V2/'changes_from_v1.md','''# S2 v1→v2变更对照

|项目|v1|v2|
|---|---|---|
|主要时点|L14待决定70%门槛|L14获批，非硬门槛，主分析保留缺失|
|H4确证性对照|简化临床LR待批准|已批准，如实命名；加HbA1c/FPG强对照仅探索性|
|S3训练|1epoch|上限30epoch、验证pinball patience5、收敛最佳模型判断通过|
|S4预算|2epoch|根据S3确认收敛epoch建议1.5倍更新，S3审批确认，所有臂跑满|
|数据扩展|各比例2epoch，计算量不匹配|各比例固定相同U、有效batch、查询数和调度，循环采样|
|冻结表征|CLS|全臂CLS+历史mean拼接；S3另报两个分量探针，仅2022诊断|
|S8|原清单|全部保留，新增L14六核心完整人群|
|TPOAb|未解释数值与记录覆盖落差|同人群分解，单位问题与低限结果并存，S1变更申请待批|
|结局/统计|v1候选定义/检验|研究者批准保持；第3节及统计段落逐字比较通过|

没有训练模型，没有更改标签/参考表、S1包、S2v1或测试封存包。S2v2尚待最终确认，不标记已冻结。
''')
save(S2/'APPROVAL_REQUEST_v2.md','''# S2 v2 审批包：待确认后冻结

方案入口：[protocol_v2.md](protocol_v2.md)。本版落实研究者全部决定，不启动S3。

- L14主、L20/L24次，70%非硬门槛；S8增加L14六核心完整人群。
- H4确证性对照为简化临床风险因素LR，新增临床风险因素+早孕HbA1c/明确FPG为探索性；19项确证性检验族、H1/H2和统计段不变。
- S3至pinball平台期：最多30epoch、连续5轮无改善，最佳检查点判断通过，提供完整曲线及CLS/mean/concat三探针验证集诊断，不作为论文结果。
- S4统一U由S3收敛epoch拟1.5倍、S3审批时确认；各臂跑满相同步数，数据比例按计算量匹配；新GPU情景表已给出。
- 所有冻结臂统一CLS+历史mean，定义、mask及空历史处理已固定。
- GDM/HDP/PE/sPTB、SGA/LGA标准与标签代码/参考表SHA不变；v1原件保留。

## TPOAb解释及独立决定

同一2019–2022人群L14记录覆盖84.215%、精确可用16.785%。无可用数值的45,419人中，94.650%涉及缺失/未识别单位、50.276%涉及可解析低于限值结果，类别重叠，不能归因于单一原因。仅处理明确单位的低于限值记录，未重合并的覆盖上界29.451%，不是实际新增数据。

S1_CHANGE_REQUEST_TPOAb_v1.md给出按报告下限替代+bit64标记的受限方案，以及必须另核实的单位问题。只读审计已完成；不等号方案、单位映射、重新标准化和封存重建均未执行。可独立决定是否批准S1变更；不批准则本版继续沿用现有S1严格数值层，不能把批准S2等同于批准S1变更。

## 算力边界

A10040GB为S3/S4、L4缓存推理。S3最多30轮的未实测容量情景为3.52–24.50 GPU小时；如确认E_conv=10，S4最低25次情景32.65–175.80小时；E_conv=20则64.05–347.84小时。全扩展3种子45次另表。这些不是实测承诺，云端吞吐须在S3科研训练前完成，S4 U与预算在S3审批确认。30轮仍未平台期不声称收敛。

## 文件与核查

outputs/v2含：TPOAb同人群覆盖归因/单位×解析表、GPU预算公式与情景、v2配置、变更对照及哈希清单。S2标签仍引用local/labels_2019_2022_s2_v1.parquet；无2023/2024封存数据访问，S6仍仅2023。

请确认S2 v2后冻结；S1变更申请请另行决定。阶段要求提交后停止，尚未进入S3。
''')
write_json(V2/'protocol_manifest.json',{'created_at':stamp(),'status':'S2_V2_AWAIT_EXPLICIT_CONFIRMATION_NOT_FROZEN','protocol_v1_sha256':sha(S2/'protocol_v1.md'),'protocol_v2_sha256':sha(S2/'protocol_v2.md'),'approval_v2_sha256':sha(S2/'APPROVAL_REQUEST_v2.md'),'label_bundle_manifest_sha256':sha(OUT/'label_bundle_manifest.json'),'unchanged_endpoint_section_sha256':hashlib.sha256(section(base,'## 3.','## 4.').encode()).hexdigest(),'changes':changes,'S1_modified':False,'S3_started':False,'test_pack_read':False})
print('S2 v2 protocol and approval package generated; locked endpoints/statistics preserved.')
