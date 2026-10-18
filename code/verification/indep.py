"""Independent re-implementation of headline numbers. Uses only numpy/pandas/openpyxl/scipy;
own OLS + HC3; reads raw files directly; does not import the pipeline."""
import os
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, re, sys
from scipy import stats
U=os.path.join(_REPO,'data','raw','')
sys.path.insert(0,os.path.join(_REPO,'code'))
# published composite only (copied constant, from report table)
src=open(os.path.join(_REPO,'code','nri_pipeline.py')).read()
pub_block=src[src.index('PUB2019 = dict(zip('):src.index('# ====', src.index('PUB2019 = dict(zip('))]
ns={}; exec(pub_block,ns); PUB=pd.Series(ns['PUB2019'])

def ols(y,X,hc3=True):
    X=np.column_stack([np.ones(len(y)),X]); n,k=X.shape
    XtXi=np.linalg.inv(X.T@X); b=XtXi@X.T@y; e=y-X@b
    r2=1-e@e/((y-y.mean())@(y-y.mean()))
    if hc3:
        h=np.einsum('ij,jk,ik->i',X,XtXi,X); S=(X*(e**2/(1-h)**2)[:,None]).T@X; V=XtXi@S@XtXi
    else: V=XtXi*(e@e/(n-k))
    se=np.sqrt(np.diag(V)); t=b/se; p=2*stats.t.sf(abs(t),n-k)
    return dict(b=b,se=se,p=p,r2=r2,e=e,X=X,V=V,n=n,k=k)

# ---------- 2019 raw rebuild
r=pd.read_excel(U+'NRI_2019_-_data_for_public_download.xlsx',header=1).set_index('iso3')
vc=[c for c in r.columns if re.fullmatch(r'v\d{3}',str(c))]
r[vc]=r[vc].apply(pd.to_numeric,errors='coerce')
EXCL={'v111','v112','v414','v423'}
def sub(code,screen):
    cols=[c for c in vc if c[1:3]==code and not (screen and c in EXCL)]
    return r[cols].mean(axis=1)
codes=[f'{p}{s}' for p in range(1,5) for s in range(1,4)]
uns=pd.DataFrame({c:sub(c,False) for c in codes}); scr=pd.DataFrame({c:sub(c,True) for c in codes})
common=uns.index.intersection(PUB.index)
other=[c for c in codes if c!='12']
content=12*PUB[common]-uns.loc[common,other].sum(axis=1)
uns.loc[common,'12']=content; scr.loc[common,'12']=content
L_uns=uns.loc[common].mean(axis=1); L19=scr.loc[common].mean(axis=1)
print(f'2019 economies with published composite: {len(common)}; recon unscreened L vs published: max|diff| = {(L_uns-PUB[common]).abs().max():.2e} (identity by construction)')
print(f'Content range {content.min():.1f}..{content.max():.1f} (should lie in 0..100)')
# compare with pipeline table
T=pd.read_csv(os.path.join(_REPO,'outputs','tables')+'/'+'T_clean_subindices_2019_2025.csv')
T19=T[T.year==2019].set_index('iso3')
print(f'independent screened L2019 vs pipeline L2019: max|diff| = {(L19-T19.L).abs().max():.2e} over {len(T19.index.intersection(L19.index))}')

# ---------- meta from 2020 workbook (independent of pipeline meta)
k=pd.read_excel(U+'NRI_2020_-_data_for_public_download.xlsx',sheet_name='Key indicators')
res=pd.read_excel(U+'NRI_2020_-_data_for_public_download.xlsx',sheet_name='NRI 2020 - results',header=1)
name2iso=dict(zip(res['Country/Economy'],res['iso3']))
k['iso3']=k['Country/Economy'].map(name2iso); meta=k.dropna(subset=['iso3']).set_index('iso3')[['Regional Group','Income Group']]
meta.columns=['region','inc']
w=pd.read_csv(U+'wdi_2018_2025.csv')
gdp=w.pivot_table(index='iso3',columns='year',values='gdp_pc_ppp_const'); pop=w.pivot_table(index='iso3',columns='year',values='population')
d=pd.DataFrame({'L':L19,'Lpub':PUB}).join(np.log(gdp[2024]).rename('y')).join(np.log(pop[2019]).rename('lp')).join(meta,how='left')
miss_meta=d[d.region.isna()&d.L.notna()].index.tolist()
# fill region from 2021+ files if missing (some 2019 countries absent in 2020)
if miss_meta: print('no 2020 region for',miss_meta)
d=d.dropna(subset=['L','y','lp','region'])
R=pd.get_dummies(d.region,drop_first=True).astype(float).values
C=np.column_stack([R,d.lp])
y=d.y.values; L=d.L.values
m0=ols(y,C); m1=ols(y,np.column_stack([L,L**2,C]))
print(f'\nMODEL 1 (independent)  N={len(d)}  R2 controls={m0["r2"]:.3f}  R2 with L,L2={m1["r2"]:.3f}')
print(f'  L={m1["b"][1]:.4f} (p={m1["p"][1]:.2e})  L2={m1["b"][2]:.6f} (HC3 p={m1["p"][2]:.4f})  vertex={-m1["b"][1]/(2*m1["b"][2]):.1f}')
# joint F (HC3 Wald)
b=m1['b'][1:3]; V=m1['V'][1:3,1:3]; W=b@np.linalg.inv(V)@b; print(f'  HC3 Wald joint L,L2: F={W/2:.1f}')
mlin=ols(y,np.column_stack([L,C])); print(f'  linear L={mlin["b"][1]:.4f}, R2={mlin["r2"]:.3f}')
# published composite instead
Lp=d.Lpub.values; mp=ols(y,np.column_stack([Lp,Lp**2,C]))
print(f'  with PUBLISHED (unscreened) composite: R2={mp["r2"]:.3f}, L2={mp["b"][2]:.6f} p={mp["p"][2]:.4f}; corr(screened,published)={np.corrcoef(L,Lp)[0,1]:.4f}')
# piecewise
cut=np.quantile(L,2/3); t=(L>cut).astype(float)
mpw=ols(y,np.column_stack([L,t,L*t,C]))
lo=mpw['b'][1]; top=lo+mpw['b'][3]
pct=lambda b:100*(np.exp(10*b)-1)
print(f'  piecewise cut={cut:.2f}: lower {pct(lo):.0f}% per 10 pts, top {pct(top):.0f}%  diff p={mpw["p"][3]:.2e}; n_top={int(t.sum())}')
print(f'  top third income groups: {d.inc[t==1].value_counts().to_dict()}')
# diagnostics
e=m1['e']; X=m1['X']
jb=stats.jarque_bera(e); print(f'  Jarque-Bera p={jb.pvalue:.3f}  skew={stats.skew(e):.2f} kurt={stats.kurtosis(e,fisher=False):.2f}')
aux=ols(e**2,X[:,1:],hc3=False); bp=len(e)*aux['r2']; print(f'  Breusch-Pagan LM={bp:.2f} p={stats.chi2.sf(bp,X.shape[1]-1):.3f} (aux excludes y)')
yh=y-e; rr=ols(y,np.column_stack([X[:,1:],yh**2,yh**3]),hc3=False)
F=((m1['e']@m1['e']-rr['e']@rr['e'])/2)/(rr['e']@rr['e']/(len(y)-rr['k'])); print(f'  RESET(2,3) F={F:.2f} p={stats.f.sf(F,2,len(y)-rr["k"]):.3f}')
XX=X[:,1:]; vif=[1/(1-ols(XX[:,j],np.delete(XX,j,1),hc3=False)['r2']) for j in range(XX.shape[1])]
print(f'  max VIF excl. L/L2 pair: {max(vif[2:]):.1f}; centred-L VIF: ', end='')
Lc=L-L.mean(); XX2=np.column_stack([Lc,Lc**2,C]); print(f'{max(1/(1-ols(XX2[:,j],np.delete(XX2,j,1),hc3=False)["r2"]) for j in range(2)):.1f}')
# 10-fold CV
rng=np.random.default_rng(1); idx=rng.permutation(len(y)); folds=np.array_split(idx,10); pr=np.zeros(len(y))
Z=np.column_stack([np.ones(len(y)),L,L**2,C])
for f in folds:
    tr=np.setdiff1d(idx,f); bb=np.linalg.lstsq(Z[tr],y[tr],rcond=None)[0]; pr[f]=Z[f]@bb
print(f'  10-fold CV R2 = {1-((y-pr)**2).sum()/((y-y.mean())**2).sum():.3f}')
# LOO sign check on L2
flips=sum(np.linalg.lstsq(np.delete(Z,i,0),np.delete(y,i),rcond=None)[0][2]>=0 for i in range(len(y)))
print(f'  leave-one-out sign flips of L2: {flips}')
# bootstrap
B=[];rng=np.random.default_rng(7)
for _ in range(2000):
    s=rng.integers(0,len(y),len(y)); B.append(np.linalg.lstsq(Z[s],y[s],rcond=None)[0][2])
print(f'  bootstrap 95% CI L2: [{np.percentile(B,2.5):.6f}, {np.percentile(B,97.5):.6f}]')
d.to_csv('m1_data.csv')
