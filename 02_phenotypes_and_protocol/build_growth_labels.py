"""Extract original reference tables and apply to 2019--2022 ONLY."""
from s2_common import *
from growth_rules_s2_v1 import apply_growth,VERSION
import xml.etree.ElementTree as E
import re,fitz
ref=S2/'local/reference_sources'
r=E.parse(ref/'zong_2021_fulltext.xml').getroot()
assert '10.1038/s41598-021-94606-6' in ''.join(r.itertext())
text=' '.join(''.join(p.itertext()) for p in r.findall('.//p'))
assert '24+0 to 24+6' in text
tab=r.find(".//table-wrap[@id='Tab3']");china=[]
for tr in tab.findall('.//tr')[2:]:
    cells=[''.join(x.itertext()).strip() for x in tr]
    assert len(cells)==15
    week=int(cells[0])
    for sex,offset in [('M',0),('F',7)]:
        vals=list(map(float,cells[1+offset:8+offset]));assert all(x<y for x,y in zip(vals,vals[1:]))
        china.append(dict(sex=sex,ga_week=week,p10_g=vals[1],p50_g=vals[3],p90_g=vals[5],source='Zong2021_Table3',source_sha256=sha(ref/'zong_2021_fulltext.xml')))
china=pd.DataFrame(china);assert len(china)==38 and set(china.ga_week)==set(range(24,43))
china.to_csv(OUT/'reference_china2021_birthweight.csv',index=False,encoding='utf-8-sig',mode='x')
inter=[]
for sex,name in [('M','boys'),('F','girls')]:
    for stem,tag in [('ig21_','newborn_standard_2014'),('ig21_verypreterm_','verypreterm_reference_2016')]:
        p=ref/(stem+name+'.pdf');doc=fitz.open(p);txt='\n'.join(page.get_text() for page in doc)
        pattern=r'(?m)^(\d{2})\+([0-6])\s*\n'+r'\s*([0-9]+\.[0-9]+)\s*\n'*6+r'\s*([0-9]+\.[0-9]+)'
        got=list(re.finditer(pattern,txt));assert len(got)>=50
        for m in got:
            wk,day=map(int,m.group(1,2));gday=7*wk+day
            if (tag=='newborn_standard_2014' and wk<33) or (tag=='verypreterm_reference_2016' and wk>=33):continue
            vals=list(map(float,m.groups()[2:]));assert len(vals)==7 and all(x<y for x,y in zip(vals,vals[1:]))
            inter.append(dict(sex=sex,ga_day=gday,p10_g=round(vals[2]*1000),p50_g=round(vals[3]*1000),p90_g=round(vals[4]*1000),source=tag,source_sha256=sha(p)))
inter=pd.DataFrame(inter);assert len(inter)==2*(43*7-24*7) and not inter.duplicated(['sex','ga_day']).any()
inter.to_csv(OUT/'reference_ig21_birthweight.csv',index=False,encoding='utf-8-sig',mode='x')
base=pd.read_parquet(LOCAL/'labels_2019_2022_s2_proposed.parquet');assert base.year.between(2019,2022).all()
out=apply_growth(base,china,inter)
out.to_parquet(LOCAL/'labels_2019_2022_s2_v1.parquet',index=False,compression='zstd')
rows=[]
for group,mask in [('all_2019_2022',out.year.between(2019,2022)),('development_2019_2021',out.year.le(2021)),('validation_2022',out.year.eq(2022))]+[(str(y),out.year.eq(y)) for y in range(2019,2023)]:
    for endpoint in ['sga_china2021','lga_china2021','sga_ig21','lga_ig21']:
        s=out.loc[mask,endpoint];n=int(s.notna().sum());pos=int(s.fillna(False).sum())
        rows.append(dict(group=group,endpoint=endpoint,total_n=int(mask.sum()),ascertained_n=n,positive_n=pos,positive_pct=pct(pos,n),unknown_n=int(s.isna().sum())))
aggregate_csv('growth_outcomes.csv',rows)
risk=[]
for lm in [14,20,24]:
    for group,mask in [('all_2019_2022',out.year.between(2019,2022)),('development_2019_2021',out.year.le(2021)),('validation_2022',out.year.eq(2022))]:
        for ep in ['sga_china2021','lga_china2021','sga_ig21','lga_ig21']:
            at=mask&out.delivery_ga_day.ge(7*lm)&out[ep].notna()
            risk.append(dict(group=group,landmark=lm,endpoint=ep,riskset_n=int(at.sum()),events_n=int(out.loc[at,ep].fillna(False).sum())))
aggregate_csv('landmark_risksets_growth.csv',risk)
cells=[];agreement=[]
for ep in ['sga','lga']:
    a=out[ep+'_china2021'];b=out[ep+'_ig21'];valid=a.notna()&b.notna();n=int(valid.sum());discord=int(a[valid].ne(b[valid]).sum())
    agreement.append(dict(endpoint=ep,common_ascertained_n=n,discordant_n=discord,agreement_pct=pct(n-discord,n)))
    for x in [False,True]:
        for y in [False,True]:cells.append(dict(endpoint=ep,china_positive=str(x),ig21_positive=str(y),common_ascertained_n=n,cell_n=int((valid&a.eq(x)&b.eq(y)).sum())))
aggregate_csv('growth_definition_agreement.csv',agreement);aggregate_csv('growth_definition_crosstabs.csv',cells)
write_json(OUT/'label_bundle_manifest.json',{'created_at':stamp(),'status':'STANDARD_SELECTED_CLINICAL_DEFINITIONS_AWAIT_S2_APPROVAL','years':[2019,2020,2021,2022],'S6_allowed_years':[2023],'excluded_sealed_years':[2024],'growth_primary':'Zong2021_Table3_completed_week_24_to_42','growth_sensitivity':'IG21_2016_24plus0_to_32plus6_and_2014_33plus0_to_42plus6','clinical_code':{'label_rules_s2_v1.py':sha(S2/'scripts/label_rules_s2_v1.py'),'label_rules_s1_v3.py':sha(S1/'scripts/label_rules_s1_v3.py'),'text_rules_s1.py':sha(S1/'scripts/text_rules_s1.py')},'growth_code_sha256':sha(S2/'scripts/growth_rules_s2_v1.py'),'reference_tables':{p.name:sha(p) for p in [OUT/'reference_china2021_birthweight.csv',OUT/'reference_ig21_birthweight.csv']},'reference_sources_manifest_sha256':sha(ref/'download_manifest.json'),'output_labels_sha256':sha(LOCAL/'labels_2019_2022_s2_v1.parquet'),'script_sha256':sha(Path(__file__)),'test_labels_generated':False,'livebirth_and_major_anomaly_adjudication':'not established by S1 pack; percentile phenotype, not confirmed healthy singleton livebirth definition'})
print('Original growth tables verified and development-only birthweight percentile labels generated.')
