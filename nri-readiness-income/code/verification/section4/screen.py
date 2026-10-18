import os
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import pandas as pd, numpy as np, re
IND,NAMES,META=pd.read_pickle('ind.pkl')
w=pd.read_csv(os.path.join(_REPO,'data','raw','wdi_2018_2025.csv')); G=np.log(w.pivot_table(index='iso3',columns='year',values='gdp_pc_ppp_const'))
# 2019 names from 2020 (codes validated by pipeline mapping); show for 2020..2025
rows=[]
for y in [2019,2020,2021,2022,2024,2025]:
    nm=NAMES.get(y) or NAMES[2020]
    gy=max(y-1,2018)
    for c in IND[y].columns:
        j=pd.concat([IND[y][c],G[gy]],axis=1).dropna()
        if len(j)>30: rows.append(dict(ed=y,id=c,name=nm.get(c,'?'),r=round(j.corr().iloc[0,1],2),n=len(j)))
T=pd.DataFrame(rows)
T.to_csv('screen_recomputed.csv',index=False)
excl=['mobile tariffs','handset prices','labor productivity','gdp per person engaged','domestic market size','domestic market scale','income inequality']
E=T[T.name.str.lower().str.contains('|'.join(excl))]
print(E.groupby('name').r.agg(['min','max','count']))
print(T[T.name.str.contains('Internet users',case=False)])
# names list across editions with max |r|
S=T.groupby('name').r.agg(['min','max']).sort_values('max',ascending=False)
pd.set_option('display.width',200); print(S.to_string())
