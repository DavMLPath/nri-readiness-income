import os
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import pandas as pd, numpy as np, re, warnings; warnings.filterwarnings('ignore')
U=os.path.join(_REPO,'data','raw','')
pat=re.compile(r'\d\.\d\.\d+')
IND,NAMES,META={},{},{}
# 2019
r=pd.read_excel(U+'NRI_2019_-_data_for_public_download.xlsx',header=1); r=r[r.iso3.notna()].set_index('iso3')
vc=[c for c in r.columns if re.fullmatch(r'v\d{3}',str(c))]
IND[2019]=r[vc].apply(pd.to_numeric,errors='coerce'); IND[2019].columns=[f'{c[1]}.{c[2]}.{c[3]}' for c in vc]
# 2020, 2021
for y in [2020,2021]:
    n=pd.read_excel(U+(f'NRI_{y}_-_data_for_public_download.xlsx' if y==2020 else f'nri-{y}-dataset.xlsx'),sheet_name='Normalised scores by indicator',header=None)
    ids=[str(x) for x in n.iloc[2]]; nm=[str(x).strip() for x in n.iloc[3]]
    b=n.iloc[4:].copy(); b.columns=['iso3','country']+ids[2:]; b=b[b.iso3.notna()].set_index('iso3')
    k=[c for c in b.columns if pat.fullmatch(c)]
    IND[y]=b[k].apply(pd.to_numeric,errors='coerce'); NAMES[y]=dict(zip(ids,nm))
# 2022-2025: locate rows automatically
for y in [2022,2023,2024,2025]:
    w=pd.read_excel(U+f'nri-{y}-dataset.xlsx',sheet_name=0,header=None)
    hdr=[i for i in range(len(w)) if 'ISO3Code' in [str(x) for x in w.iloc[i]]][0]
    idrow=[i for i in range(len(w)) if sum(bool(pat.fullmatch(str(x))) for x in w.iloc[i])>50][0]
    cols=[str(x) for x in w.iloc[hdr]]
    data=w[[str(x)!='nan' and str(w.iloc[i,1])!='nan' for i,x in enumerate(w.iloc[:,0])]].copy() if False else w.copy()
    data.columns=cols
    data=data[data['ISO3Code'].astype(str).str.fullmatch(r'[A-Z]{3}')].set_index('ISO3Code')
    sc=[c for c in cols if re.fullmatch(r'\d\.\d\.\d+\.score',c)]
    X=data[sc].apply(pd.to_numeric,errors='coerce'); X.columns=[c[:-6] for c in sc]; IND[y]=X
    # names: the id row holds ids; names row is the row above data header? find a row with many long strings
    nmrow=[i for i in range(len(w)) if i not in (hdr,idrow) and sum(bool(re.search(r'[a-z]{4}',str(x))) and len(str(x))>8 for x in w.iloc[i])>40]
    NAMES[y]={}
    if nmrow:
        ids=[str(x) for x in w.iloc[idrow]]; nms=[str(x) for x in w.iloc[nmrow[0]]]
        NAMES[y]={a:b for a,b in zip(ids,nms) if pat.fullmatch(a)}
    META[y]=data[['region','inc.group']]
print('== 4.1 coverage')
cov={y:len(IND[y]) for y in sorted(IND)}; print(cov)
used=[2019,2020,2021,2022,2024,2025]
print('union of used editions',len(set().union(*[set(IND[y].index) for y in used])), ' union incl 2023',len(set().union(*[set(IND[y].index) for y in IND])))
print('== zeros/blanks per edition')
for y in sorted(IND): X=IND[y]; print(y,'zeros',int((X==0).sum().sum()),'blank',int(X.isna().sum().sum()),'indicators',X.shape[1])
print('== code meaning changes 2021-2025')
norm=lambda s: re.sub(r'[^a-z0-9]','',str(s).lower())
eds=[2021,2022,2023,2024,2025]
print({y:len(NAMES[y]) for y in eds})
common=sorted(set.intersection(*[set(IND[y].columns) for y in eds]))
ch=[c for c in common if len({norm(NAMES[y].get(c)) for y in eds})>1]
print('common codes',len(common),'changed',len(ch))
rel=[]
for c in ch:
    nm=[NAMES[y].get(c) for y in eds]
    print('  ',c,' | '.join(dict.fromkeys(nm)))
pd.to_pickle((IND,NAMES,META),'ind.pkl')
