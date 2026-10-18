"""
referee_checks.py
Checks added after the internal review (6 October 2026):
  1. Exact Oster (2019) delta (cubic solution, as in psacalc), with a simulation check of the formula
  2. Box-Cox test of the log transformation of income
  3. Sub-indices with all development controls; region-by-region exclusions for H1 and H3
  4. Wild cluster bootstrap with region clusters (Webb weights, null imposed)
Run from the replication folder: python referee_checks.py > referee_checks_output.txt
"""
import io,contextlib,pandas as pd,numpy as np
src=open('test_controls_all.py').read().split("hdr('A. H1")[0].replace("hdr('0. OVERLAP","(lambda *a:None)('0")
with contextlib.redirect_stdout(io.StringIO()): exec(src)
def oster_delta(y,x,W,rmax,bstar=0.0):
    so=sm.OLS(y,sm.add_constant(x)).fit(); lo=sm.OLS(y,sm.add_constant(pd.concat([x,W],axis=1))).fit()
    bo,ro,bt,rt=so.params.iloc[1],so.rsquared,lo.params.iloc[1],lo.rsquared
    sy=y.var(); sx=x.var(); tx=sm.OLS(x,sm.add_constant(W)).fit().resid.var()
    b=bt-bstar
    num=b*(rt-ro)*sy*tx + b*sx*tx*(bo-bt)**2 + 2*b**2*(tx*(bo-bt)*sx) + b**3*(tx*sx-tx**2)
    den=(rmax-rt)*sy*(bo-bt)*sx + b*(rmax-rt)*sy*(sx-tx) + b**2*(tx*(bo-bt)*sx) + b**3*(tx*sx-tx**2)
    approx=bt*(rt-ro)/((bo-bt)*(rmax-rt))
    return num/den, approx, bo,ro,bt,rt, tx/sx
f=full
for lab,W in [('region+pop',f[BASE]),('region+pop+all',f[BASE+ALLC])]:
    for rmax in [1.0, min(1,1.3*sm.OLS(f.lgdp,sm.add_constant(pd.concat([f.L,W],axis=1))).fit().rsquared)]:
        print(lab, 'Rmax',round(rmax,3), [round(v,3) for v in oster_delta(f.lgdp,f.L,W,rmax)])
# simulation check of formula: generate data with known selection
rng=np.random.default_rng(0); n=200000
w1=rng.normal(size=n); w2=rng.normal(size=n)  # w1 observed, w2 unobserved
x=w1+w2+rng.normal(size=n); yy=0.0*x+w1+w2+rng.normal(size=n)*0.5
X=pd.Series(x); Y=pd.Series(yy); W=pd.DataFrame({'w1':w1})
full_r2=sm.OLS(Y,sm.add_constant(pd.DataFrame({'x':x,'w1':w1,'w2':w2}))).fit().rsquared
print('sim: true beta 0, equal selection -> delta should be ~1:', [round(v,3) for v in oster_delta(Y,X,W,full_r2)][:2])
# R2 of controls only
print('R2 controls only (region+pop+all):', sm.OLS(f.lgdp,sm.add_constant(f[BASE+ALLC])).fit().rsquared)
print('--- Box-Cox ---')
d=d0; Y=np.exp(d.lgdp); X=sm.add_constant(d[['L','L2']+BASE]); n=len(d); gm=np.exp(np.log(Y).mean())
def ll(l):
    z=(Y**l-1)/l if abs(l)>1e-9 else np.log(Y)
    z=z/gm**(l-1); r=sm.OLS(z,X).fit(); return -n/2*np.log(r.ssr/n)
grid=np.linspace(-0.5,1,301); L=[ll(l) for l in grid]; lh=grid[int(np.argmax(L))]
print('lambda hat',lh,'LR log vs hat',2*(max(L)-ll(0)), 'CI',grid[np.array(L)>=max(L)-1.92][[0,-1]])
z=(Y**lh-1)/lh; r=sm.OLS(z,X).fit(cov_type='HC3'); print('at lambda hat: L2 p',r.pvalues.L2,'L p',r.pvalues.L)
r=sm.OLS(z,sm.add_constant(d[['L']+BASE])).fit(cov_type='HC3'); print('linear L p at lambda hat',r.pvalues.L)
print('--- exclusions, sub-indices, clustered ---')
d=d0; pct=lambda b:100*(np.exp(10*b)-1)
print('Oster exact N=119 region+pop:', [round(v,3) for v in oster_delta(d.lgdp,d.L,d[BASE],1.0)][:2])
print('Oster exact N=110 region+pop, Rmax=1.3*Rt:', [round(v,3) for v in oster_delta(full.lgdp,full.L,full[BASE],min(1,1.3*0.879))][:2])
# M2 with all controls
r=sm.OLS(full.lgdp,sm.add_constant(full[SUBS+BASE+ALLC])).fit(cov_type='HC3')
print('M2+all: ', {s:(round(r.params[s],4),round(r.pvalues[s],3)) for s in ['individuals','trust','access','future_tech','sdg_contribution']})
# H1 all controls drop each region
for g in d.region.unique():
    s=full[full.region!=g]; Rr=[c for c in BASE if c=='lpop' or s[c].sum()>0]
    rr=sm.OLS(s.lgdp,sm.add_constant(s[['L']+Rr+ALLC])).fit(cov_type='HC3'); print(f'  all controls w/o {g}: N={len(s)} L={rr.params.L:.4f} p={rr.pvalues.L:.3f}')
# H3 drop each region (region+pop)
for g in d.region.unique():
    s=d[d.region!=g].copy(); cut=s.L.quantile(2/3); s['t']=(s.L>cut).astype(float); s['Lt']=s.L*s.t
    Rr=[c for c in BASE if c=='lpop' or s[c].sum()>0]
    rr=sm.OLS(s.lgdp,sm.add_constant(s[['L','t','Lt']+Rr])).fit(cov_type='HC3')
    print(f'  H3 w/o {g}: lower {pct(rr.params.L):.0f}% top {pct(rr.params.L+rr.params.Lt):.0f}% p={rr.pvalues.Lt:.3f}')
# quadratic with all controls
q=sm.OLS(full.lgdp,sm.add_constant(full[['L','L2']+BASE+ALLC])).fit(cov_type='HC3'); print('quad all controls L2',q.params.L2,q.pvalues.L2)
# R2 readiness alone
print('R2 L alone',sm.OLS(d.lgdp,sm.add_constant(d[['L']])).fit().rsquared)
# wild cluster bootstrap (Webb) all controls, null imposed, region clusters
def wcb(df,cols,term,B=9999,seed=1):
    X=sm.add_constant(df[cols]); y=df.lgdp.values; cl=df.region.values; G=np.unique(cl)
    def tstat(yv):
        m=sm.OLS(yv,X).fit(cov_type='cluster',cov_kwds={'groups':pd.factorize(cl)[0]}); return m.params[term]/m.bse[term]
    t0=tstat(y); Xr=X.drop(columns=[term]); mr=sm.OLS(y,Xr).fit(); fr=mr.fittedvalues.values; er=mr.resid.values
    rng=np.random.default_rng(seed); w6=np.array([-np.sqrt(1.5),-1,-np.sqrt(.5),np.sqrt(.5),1,np.sqrt(1.5)]); c=0
    idx={g:np.where(cl==g)[0] for g in G}
    for _ in range(B):
        v=np.empty(len(y)); 
        for g in G: v[idx[g]]=rng.choice(w6)
        c+= abs(tstat(fr+er*v))>=abs(t0)
    return t0,(c+1)/(B+1)
print('WCB all controls L:',wcb(full,['L']+BASE+ALLC,'L',B=1999))
print('WCB baseline L2:',wcb(d,['L','L2']+BASE,'L2',B=1999))
print('WCB M2 individuals:',wcb(d,SUBS+BASE,'individuals',B=1999))
print('--- growth windows and 2019-based inequality model ---')
for nb in [2022,2024,2025]:
    d=pd.DataFrame({'g':G[2024]-G[2019],'lny0':G[2019],'L0':ed(2019).L,'dL':ed(nb).L-ed(2019).L,'lpop':POP[2019]}).join(meta).dropna()
    R=regdum(d); d=d.join(R); r=sm.OLS(d.g,sm.add_constant(d[['dL','lny0','L0','lpop']+list(R.columns)])).fit(cov_type='HC3')
    print(nb,len(d),round(r.params.dL,5),round(r.pvalues.dL,3))
gini=GINI[(GINI.year>=2018)&(GINI.year<=2024)].groupby('iso3')['gini'].mean()
d=ed(2019).join(np.log(gini).rename('lg'),how='inner').join(meta).join(POP[2019].rename('lpop')).dropna(subset=SUBS+['lg','lpop','region'])
R=regdum(d); d=d.join(R); r=sm.OLS(d.lg,sm.add_constant(d[SUBS+['lpop']+list(R.columns)])).fit(cov_type='HC3'); print('M4 2019',len(d),r.params.individuals,r.pvalues.individuals)
