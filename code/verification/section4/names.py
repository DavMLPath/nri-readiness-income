import os
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import pandas as pd, re
U=os.path.join(_REPO,'data','raw',''); pat=re.compile(r'\d\.\d\.\d+')
IND,NAMES,META=pd.read_pickle('ind.pkl')
for y,nr,hr in [(2022,2,4),(2023,2,4),(2024,133,135),(2025,3,5)]:
    w=pd.read_excel(U+f'nri-{y}-dataset.xlsx',sheet_name=0,header=None)
    h=[str(x) for x in w.iloc[hr]]; nm=[str(x).strip() for x in w.iloc[nr]]
    NAMES[y]={c[:-6]:n for c,n in zip(h,nm) if re.fullmatch(r'\d\.\d\.\d+\.score',c)}
norm=lambda s: re.sub(r'[^a-z0-9]','',str(s).lower())
eds=[2021,2022,2023,2024,2025]
common=sorted(set.intersection(*[set(IND[y].columns) for y in eds]))
ch=[c for c in common if len({norm(NAMES[y].get(c)) for y in eds})>1]
print('common',len(common),'changed (normalized names)',len(ch))
for c in ch: print('  ',c,' | '.join(dict.fromkeys(NAMES[y].get(c) for y in eds)))
pd.to_pickle((IND,NAMES,META),'ind.pkl')
