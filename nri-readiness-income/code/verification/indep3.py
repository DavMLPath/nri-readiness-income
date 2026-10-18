import os
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
exec(open('indep.py').read().split('# ---------- 2019 raw rebuild')[0])
T=pd.read_csv(os.path.join(_REPO,'outputs','tables')+'/'+'T_clean_subindices_2019_2025.csv')
P=T[T.year.isin([2019,2020,2022,2024,2025])]
bal=P.groupby('iso3').filter(lambda g: len(g)==5)
within=((bal.L-bal.groupby('iso3').L.transform('mean'))**2).sum()/((bal.L-bal.L.mean())**2).sum()
print(f'within-country share of variance in L (balanced, {bal.iso3.nunique()} economies, 5 editions): {within:.3f}')
allp=P.groupby('iso3').filter(lambda g: len(g)>=2)
w2=((allp.L-allp.groupby('iso3').L.transform('mean'))**2).sum()/((allp.L-allp.L.mean())**2).sum()
print(f'  unbalanced ({allp.iso3.nunique()} economies): {w2:.3f}')
wide=P.pivot(index='iso3',columns='year',values='L'); print('  adjacent corr:',[round(wide[a].corr(wide[b]),3) for a,b in [(2019,2020),(2020,2022),(2022,2024),(2024,2025)]])
# growth model M5
d=pd.read_csv('m1_data.csv',index_col=0)
w=pd.read_csv(U+'wdi_2018_2025.csv'); g=np.log(w.pivot_table(index='iso3',columns='year',values='gdp_pc_ppp_const')); pp=np.log(w.pivot_table(index='iso3',columns='year',values='population'))
L=T.pivot(index='iso3',columns='year',values='L')
m=pd.DataFrame({'g':g[2024]-g[2019],'y0':g[2019],'L0':L[2019],'dL':L[2025]-L[2019],'lp':pp[2019]}).join(d.region).dropna()
R=pd.get_dummies(m.region,drop_first=True).astype(float)
o=ols(m.g.values,np.column_stack([m.dL,m.y0,m.L0,m.lp,R.values]))
print(f'M5 N={o["n"]}: dL {o["b"][1]:.5f} p={o["p"][1]:.4f}; 1 SD of dL ({m.dL.std():.2f} pts) -> {100*(np.exp(o["b"][1]*m.dL.std())-1):.1f}% extra cumulative growth; mean growth {100*(np.exp(m.g.mean())-1):.1f}%')
# reverse-timing check: does past GDP growth predict later readiness change? (feedback)
m['g_prior']=g[2019]-g[2018] if 2018 in g.columns else np.nan
