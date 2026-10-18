import os
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
exec(open('indep.py').read().split('# ---------- meta')[0])   # reuse own OLS + own 2019 rebuild only
from scipy import stats
d=pd.read_csv('m1_data.csv',index_col=0)
# sub-indices (own rebuild)
names=dict(zip([f'{p}{s}' for p in range(1,5) for s in range(1,4)],['access','content','future_tech','individuals','businesses','governments','trust','regulation','inclusion','economy','quality_of_life','sdg_contribution']))
S=scr.loc[common].rename(columns=names); SU=uns.loc[common].rename(columns=names)
d=d.join(S).join(SU.add_suffix('_u'))
d['dig']=r[['v211','v212','v213','v216']].mean(axis=1); d['edu']=r[['v214','v215']].mean(axis=1)
d['afford']=r[['v111','v112']].mean(axis=1)
R=pd.get_dummies(d.region,drop_first=True).astype(float); base=np.column_stack([R.values,d.lp])
y=d.y.values; SUBS=list(names.values())
def coef(cols,data=d,extra=None):
    X=data[cols].values if extra is None else np.column_stack([data[cols].values,extra])
    return ols(data.y.values,X)
m2=coef(SUBS,extra=base)
print('MODEL 2 (own rebuild, N=%d, R2=%.3f)'%(m2['n'],m2['r2']))
for i,c in enumerate(SUBS): 
    if m2['p'][i+1]<.1: print(f'   {c:16s} {m2["b"][i+1]:+.4f} p={m2["p"][i+1]:.4f}')
print(f'   access screened {m2["b"][1]:+.4f} p={m2["p"][1]:.3f}')
mu=ols(y,np.column_stack([d[[c+'_u' for c in SUBS]].values,base]))
print(f'   access UNSCREENED {mu["b"][1]:+.4f} p={mu["p"][1]:.4f}')
ma=ols(y,np.column_stack([d.afford.values,base])); print(f'   affordability alone + region + pop R2={ma["r2"]:.3f}  (corr afford-lnGDP {np.corrcoef(d.afford,y)[0,1]:.2f})')
# digital/education split
dd=d.dropna(subset=['dig','edu']); Rb=pd.get_dummies(dd.region,drop_first=True).astype(float)
oth=[s for s in SUBS if s!='individuals']
ms=ols(dd.y.values,np.column_stack([dd[oth+['dig','edu']].values,Rb.values,dd.lp]))
print(f'   H2 split N={len(dd)}: digital {ms["b"][12]:+.4f} p={ms["p"][12]:.4f}; education {ms["b"][13]:+.4f} p={ms["p"][13]:.4f}')

# ---------- controls rebuilt from raw
w=pd.read_csv(U+'wdi_controls_2015_2025.csv')
V=['tertiary_enrol','urban_share','electricity','life_exp','investment','industry_share','resource_rents']
def pre(df,cols):
    a=df[df.year.between(2017,2019)].groupby('iso3')[cols].mean(); b=df[df.year.between(2015,2019)].groupby('iso3')[cols].mean()
    return a.fillna(b.reindex(a.index))
C=pre(w,V)
G=[]
for dim in ['ge','rl','rq','cc']:
    g=pd.read_excel(U+'WGI_2026_Governance_Estimates_and_Scores__1996-2025_.xlsx',sheet_name=dim)
    g=g[['Economy (code)','Year','Governance estimate (approx. -2.5 to +2.5)']]; g.columns=['iso3','year',dim]; g[dim]=pd.to_numeric(g[dim],errors='coerce'); G.append(pre(g,[dim]))
C=C.join(pd.concat(G,axis=1),how='outer'); C['inst']=C[['ge','rl','rq','cc']].mean(axis=1)
ALL=V+['inst']
f=d.join(C[ALL]).dropna(subset=ALL); Rf=pd.get_dummies(f.region,drop_first=True).astype(float)
yf=f.y.values; bf=np.column_stack([Rf.values,f.lp])
a=ols(yf,np.column_stack([f.L,bf])); b=ols(yf,np.column_stack([f.L,bf,f[ALL].values]))
pct=lambda x:100*(np.exp(10*x)-1)
print(f'\nH1 WITH ALL CONTROLS (own rebuild) N={len(f)}: L {a["b"][1]:.4f} -> {b["b"][1]:.4f} (HC3 p={b["p"][1]:.4f}); retained {100*b["b"][1]/a["b"][1]:.0f}%; {pct(b["b"][1]):.0f}% per 10 pts; R2 {b["r2"]:.3f}')
s0=ols(yf,f.L.values[:,None]); bt,rt,bd,rd=s0['b'][1],s0['r2'],b['b'][1],b['r2']
for rmax in [min(1,1.3*rd),1.0]:
    print(f'   Oster approx (Rmax={rmax:.2f}): delta={bd*(rd-rt)/((bt-bd)*(rmax-rd)):.2f}; beta*(delta=1)={bd-(bt-bd)*(rmax-rd)/(rd-rt):.4f}')
# Oster with region+pop as the "observed" baseline instead of nothing
bt2,rt2=a['b'][1],a['r2']; print(f'   Oster from region+pop baseline: delta={bd*(rd-rt2)/((bt2-bd)*(1-rd)):.2f}')
# without the basic-development block
nb=[c for c in ALL if c not in ['urban_share','electricity','life_exp']]
c2=ols(yf,np.column_stack([f.L,bf,f[nb].values])); print(f'   excluding urban/electricity/life-exp block: L {c2["b"][1]:.4f} p={c2["p"][1]:.2e} ({pct(c2["b"][1]):.0f}% per 10)')
# each block alone
for blk in [['tertiary_enrol'],['urban_share','electricity','life_exp'],['investment','industry_share','resource_rents'],['inst']]:
    c3=ols(yf,np.column_stack([f.L,bf,f[blk].values])); print(f'   + {blk}: L {c3["b"][1]:.4f} p={c3["p"][1]:.2e}')
# ---------- heteroscedasticity: where, and does it matter?
m1=ols(y,np.column_stack([d.L,d.L**2,base])); e=m1['e']
print('\nHETEROSCEDASTICITY in Model 1: residual SD by readiness tercile:',
      pd.Series(e).groupby(pd.qcut(d.L.values,3,labels=['low','mid','top'])).std().round(3).to_dict())
print('   residual SD by region:',pd.Series(e,index=d.index).groupby(d.region).std().round(3).to_dict())
# FGLS: model log e^2 on L and region, reweight
aux=ols(np.log(e**2),np.column_stack([d.L,R.values]),hc3=False); wts=1/np.exp(aux['X']@aux['b'])
sw=np.sqrt(wts); X=np.column_stack([np.ones(len(y)),d.L,d.L**2,base])
bw=np.linalg.lstsq(X*sw[:,None],y*sw,rcond=None)[0]
ew=y-X@bw; XtWX=np.linalg.inv((X*wts[:,None]).T@X); Vw=XtWX@((X*(wts**2*ew**2)[:,None]).T@X)@XtWX; sew=np.sqrt(np.diag(Vw))
print(f'   FGLS (weights from residual-variance model): L {bw[1]:.4f} (p={2*stats.norm.sf(abs(bw[1]/sew[1])):.1e}), L2 {bw[2]:.6f} (p={2*stats.norm.sf(abs(bw[2]/sew[2])):.4f})')
for nm,ty in [('HC0',0),('HC1',1)]:
    XtXi=np.linalg.inv(X.T@X); S_=(X*(e**2)[:,None]).T@X*(len(y)/(len(y)-X.shape[1]) if ty else 1); V_=XtXi@S_@XtXi
    print(f'   {nm}: L2 p={2*stats.t.sf(abs(m1["b"][2]/np.sqrt(V_[2,2])),len(y)-X.shape[1]):.4f}', end=';')
print(f' HC3: L2 p={m1["p"][2]:.4f}; classical: L2 p={ols(y,X[:,1:],hc3=False)["p"][2]:.4f}')
# wild bootstrap (Rademacher) p for L2, null imposed
Xr=np.delete(X,2,1); br=np.linalg.lstsq(Xr,y,rcond=None)[0]; er=y-Xr@br; tobs=m1['b'][2]/m1['se'][2]; rng=np.random.default_rng(3); cnt=0
for _ in range(1999):
    ys=Xr@br+er*rng.choice([-1,1],len(y)); mm=ols(ys,X[:,1:]); cnt+=abs(mm['b'][2]/mm['se'][2])>=abs(tobs)
print(f'   wild-bootstrap (null imposed) p for L2 = {(cnt+1)/2000:.4f}')
# ---------- M2 diagnostics
e2=m2['e']; print(f'\nMODEL 2 diagnostics: JB p={stats.jarque_bera(e2).pvalue:.3f}; BP p={stats.chi2.sf(len(e2)*ols(e2**2,m2["X"][:,1:],hc3=False)["r2"],m2["X"].shape[1]-1):.3f}')
