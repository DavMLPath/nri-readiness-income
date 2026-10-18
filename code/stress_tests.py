"""
Adversarial stress tests of the three core claims.
  A  level association + flattening (H1, H3)
  B  Individuals and Trust carry it (H2)
  C  readiness gains go with growth (H6)
"""
import io, contextlib, warnings, itertools
warnings.filterwarnings('ignore')
src = open('nri_pipeline.py').read().split('# ================================================================== STEP 5')[0]
src = src.replace("LOG = open(os.path.join(OUT_DIR, 'log.txt'), 'w'); sys.stdout = Tee(sys.__stdout__, LOG)", "")
with contextlib.redirect_stdout(io.StringIO()): exec(src)
from statsmodels.stats.outliers_influence import OLSInfluence

OIL = {'SAU', 'ARE', 'QAT', 'KWT', 'OMN', 'BHR', 'NGA', 'AGO', 'DZA', 'IRN', 'AZE', 'KAZ', 'VEN', 'TTO', 'BRN', 'IRQ', 'LBY', 'GAB', 'COG'}
pct = lambda b: 100 * (np.exp(10 * b) - 1)
def frame(ny, gy):
    d = ed(ny).join(G[gy].rename('lgdp'), how='inner').join(meta).join(POP[ny].rename('lpop')).dropna(subset=SUBS + ['lgdp', 'lpop', 'region'])
    d['L2'] = d.L ** 2; return d
def ctrl(d, which):
    if which == 'none': return d, []
    R = regdum(d); d = d.join(R)
    return d, list(R.columns) + (['lpop'] if which == 'region+pop' else [])

# ============================================================ A
print('=' * 100); print('A. LEVEL ASSOCIATION AND FLATTENING'); print('=' * 100)
d = frame(2019, 2024); d, C = ctrl(d, 'region+pop')
# A1 Oster (2019) coefficient stability, linear readiness
short = sm.OLS(d.lgdp, sm.add_constant(d[['L']])).fit()
long = sm.OLS(d.lgdp, sm.add_constant(d[['L'] + C])).fit()
bt, rt, bd, rd = short.params.L, short.rsquared, long.params.L, long.rsquared
for rmax in [min(1, 1.3 * rd), 1.0]:
    delta = bd * (rd - rt) / ((bt - bd) * (rmax - rd)) if bt != bd else np.inf
    bstar = bd - 1 * (bt - bd) * (rmax - rd) / (rd - rt)
    print(f'A1 Oster: beta uncontrolled {bt:.4f} (R2 {rt:.3f}) -> controlled {bd:.4f} (R2 {rd:.3f}); Rmax={rmax:.3f}: '
          f'delta needed to reach zero = {delta:.2f}; bias-adjusted beta at delta=1 = {bstar:.4f}')

# A2 sample attacks
def m1(dd, C):
    r = sm.OLS(dd.lgdp, sm.add_constant(dd[['L', 'L2'] + C])).fit(cov_type='HC3')
    cut = dd.L.quantile(2 / 3); t = (dd.L > cut).astype(float)
    rp = sm.OLS(dd.lgdp, sm.add_constant(pd.concat([dd[['L']], t.rename('t'), (dd.L * t).rename('Lt'), dd[C]], axis=1))).fit(cov_type='HC3')
    return dict(N=int(r.nobs), R2=round(r.rsquared, 3), L2=r.params.L2, p_L2=r.pvalues.L2,
                low=pct(rp.params.L), top=pct(rp.params.L + rp.params.Lt), p_split=rp.pvalues.Lt)
o = sm.OLS(d.lgdp, sm.add_constant(d[['L', 'L2'] + C])).fit()
cook = pd.Series(OLSInfluence(o).cooks_distance[0], index=d.index)
tests = {'baseline': d, 'drop 5 most influential': d.drop(index=cook.nlargest(5).index),
         'drop 10 most influential': d.drop(index=cook.nlargest(10).index),
         'drop population < 1 million': d[d.lpop >= np.log(1e6)], 'drop oil exporters': d[~d.index.isin(OIL)],
         'drop Europe': d[d.region != 'Europe'], 'drop Africa': d[d.region != 'Africa']}
rows = []
for k, dd in tests.items():
    CC = [c for c in C if c == 'lpop' or dd[c].sum() > 0]
    rows.append(dict(sample=k, **m1(dd, CC)))
A2 = pd.DataFrame(rows); print('\nA2 sample attacks'); print(A2.round(4).to_string(index=False))
print('   most influential:', ', '.join(cook.nlargest(5).index))

# A3 specification curve
spec = []
for ny, gy, cw, samp in itertools.product([2019, 2020, 2021, 2022], [2022, 2023, 2024, 2025], ['none', 'region', 'region+pop'], ['all', 'no oil', 'no small']):
    if gy <= ny: continue
    dd = frame(ny, gy)
    if samp == 'no oil': dd = dd[~dd.index.isin(OIL)]
    if samp == 'no small': dd = dd[dd.lpop >= np.log(1e6)]
    dd, CC = ctrl(dd, cw); spec.append(dict(ny=ny, gy=gy, controls=cw, sample=samp, **m1(dd, CC)))
S = pd.DataFrame(spec)
print(f'\nA3 specification curve: {len(S)} specifications')
print(f'   L2 negative: {(S.L2 < 0).mean():.0%};  L2 negative and p<0.05: {((S.L2 < 0) & (S.p_L2 < .05)).mean():.0%}')
print(f'   split: lower > top in {(S.low > S.top).mean():.0%}; difference p<0.05 in {(S.p_split < .05).mean():.0%}')
print(f'   lower-group effect range {S.low.min():.0f}% to {S.low.max():.0f}%; top-group {S.top.min():.0f}% to {S.top.max():.0f}%')
print('   by controls:'); print(S.groupby('controls').apply(lambda g: pd.Series({'n': len(g), 'L2<0 & p<.05': ((g.L2 < 0) & (g.p_L2 < .05)).mean(), 'split p<.05': (g.p_split < .05).mean()})).round(2).to_string())

# ============================================================ B
print('\n' + '=' * 100); print('B. WHICH DIMENSIONS: INDIVIDUALS AND TRUST'); print('=' * 100)
for pre in ['2.1', '3.1']:
    print(f'{pre} indicators, 2020 names and 2019 code check:')
    for c in [x for x in IND[2020].columns if x.startswith(pre + '.')]:
        j = pd.concat([IND[2019].get(c), IND[2020][c]], axis=1).dropna() if c in IND[2019].columns else pd.DataFrame()
        rg = pd.concat([IND[2020][c], G[2019]], axis=1).dropna().corr().iloc[0, 1]
        print(f'   {c} {IND_NAMES[2020][c][:40]:40s} r(2019 code, 2020) = {j.corr().iloc[0,1] if len(j) else float("nan"):.3f}   r with ln GDP {rg:.2f}')
X = IND[2019]
dig = [c for c in ['2.1.1', '2.1.2', '2.1.3', '2.1.6'] if c in X.columns]; edu = [c for c in ['2.1.4', '2.1.5'] if c in X.columns]
d = frame(2019, 2024); d, C = ctrl(d, 'region+pop')
d['ind_digital'] = X[dig].mean(axis=1).reindex(d.index); d['ind_education'] = X[edu].mean(axis=1).reindex(d.index)
print(f'\nB1 Individuals split: digital = {dig} (Internet users, mobile broadband, social networks, ICT skills); education = {edu} (tertiary, literacy)')
print(f'   corr(digital, education) = {d[["ind_digital","ind_education"]].corr().iloc[0,1]:.2f}; missing education cells: {int(d.ind_education.isna().sum())}')
others = [s for s in SUBS if s != 'individuals']
dd = d.dropna(subset=['ind_digital', 'ind_education'])
r = sm.OLS(dd.lgdp, sm.add_constant(dd[others + ['ind_digital', 'ind_education'] + C])).fit(cov_type='HC3')
print(f'   N={int(r.nobs)}  digital part {r.params.ind_digital:+.4f} (p={r.pvalues.ind_digital:.4f})   education part {r.params.ind_education:+.4f} (p={r.pvalues.ind_education:.4f})   trust {r.params.trust:+.4f} (p={r.pvalues.trust:.4f})')
for part in ['ind_digital', 'ind_education']:
    rr = sm.OLS(dd.lgdp, sm.add_constant(dd[others + [part] + C])).fit(cov_type='HC3')
    print(f'   only {part:14s}: {rr.params[part]:+.4f} (p={rr.pvalues[part]:.4f})')

# B2 across all 15 year pairs, and sample attacks
rows = []
for ny, gy in itertools.product([2019, 2020, 2021, 2022], [2022, 2023, 2024, 2025]):
    if gy <= ny: continue
    dd = frame(ny, gy); dd, CC = ctrl(dd, 'region+pop')
    r = sm.OLS(dd.lgdp, sm.add_constant(dd[SUBS + CC])).fit(cov_type='HC3')
    rows.append(dict(ny=ny, gy=gy, ind=r.params.individuals, p_ind=r.pvalues.individuals, trust=r.params.trust, p_trust=r.pvalues.trust))
B2 = pd.DataFrame(rows)
print(f'\nB2 across 15 year pairs: Individuals p<0.05 in {(B2.p_ind < .05).sum()}/15 (coef {B2.ind.min():.4f}-{B2.ind.max():.4f});  '
      f'Trust p<0.05 in {(B2.p_trust < .05).sum()}/15 (coef {B2.trust.min():.4f}-{B2.trust.max():.4f})')
d = frame(2019, 2024); d, C = ctrl(d, 'region+pop')
o = sm.OLS(d.lgdp, sm.add_constant(d[SUBS + C])).fit(); cook = pd.Series(OLSInfluence(o).cooks_distance[0], index=d.index)
print('B3 sample attacks (NRI 2019 -> GDP 2024):')
for k, dd in {'drop 5 most influential': d.drop(index=cook.nlargest(5).index), 'drop oil exporters': d[~d.index.isin(OIL)],
              'drop population < 1 million': d[d.lpop >= np.log(1e6)], 'drop Europe': d[d.region != 'Europe'], 'drop Africa': d[d.region != 'Africa']}.items():
    CC = [c for c in C if c == 'lpop' or dd[c].sum() > 0]
    r = sm.OLS(dd.lgdp, sm.add_constant(dd[SUBS + CC])).fit(cov_type='HC3')
    print(f'   {k:28s} N={int(r.nobs):3d}  Individuals {r.params.individuals:+.4f} (p={r.pvalues.individuals:.3f})  Trust {r.params.trust:+.4f} (p={r.pvalues.trust:.3f})')

# ============================================================ C
print('\n' + '=' * 100); print('C. READINESS GAINS AND GROWTH'); print('=' * 100)
def growth(a0, a1, n0, n1, extra=None, samp='all'):
    dd = pd.DataFrame({'g': G[a1] - G[a0], 'lny0': G[a0], 'L0': ed(n0).L, 'dL': ed(n1).L - ed(n0).L, 'lpop': POP[a0],
                       'covid': G[2020] - G[2019]}).join(meta).dropna()
    if samp == 'no oil': dd = dd[~dd.index.isin(OIL)]
    if samp == 'no small': dd = dd[dd.lpop >= np.log(1e6)]
    R = regdum(dd); dd = dd.join(R); cc = ['dL', 'lny0', 'L0', 'lpop'] + list(R.columns) + (extra or [])
    return dd, cc, sm.OLS(dd.g, sm.add_constant(dd[cc])).fit(cov_type='HC3')
dd, cc, r = growth(2019, 2024, 2019, 2025)
o = sm.OLS(dd.g, sm.add_constant(dd[cc])).fit(); cook = pd.Series(OLSInfluence(o).cooks_distance[0], index=dd.index)
print(f'C0 baseline: dL {r.params.dL:+.5f} p={r.pvalues.dL:.4f}')
dd2, cc2, r2 = growth(2019, 2024, 2019, 2025, extra=['covid'])
print(f'C1 + COVID depth (dln y 2019-20): dL {r2.params.dL:+.5f} p={r2.pvalues.dL:.4f}; covid {r2.params.covid:+.3f} p={r2.pvalues.covid:.4f}')
for k, s in [('no oil', 'no oil'), ('no small', 'no small')]:
    _, _, rr = growth(2019, 2024, 2019, 2025, samp=s); print(f'C2 {k:9s}: N={int(rr.nobs)} dL {rr.params.dL:+.5f} p={rr.pvalues.dL:.4f}')
d5 = dd.drop(index=cook.nlargest(5).index)
rr = sm.OLS(d5.g, sm.add_constant(d5[cc])).fit(cov_type='HC3'); print(f'C3 drop 5 most influential ({", ".join(cook.nlargest(5).index)}): dL {rr.params.dL:+.5f} p={rr.pvalues.dL:.4f}')
# C4 reverse timing: does pre-period growth predict later readiness gains?
rv = pd.DataFrame({'dL': ed(2025).L - ed(2019).L, 'g_pre': G[2019] - G[2018], 'L0': ed(2019).L, 'lny0': G[2019], 'lpop': POP[2019]}).join(meta).dropna()
R = regdum(rv); rv = rv.join(R)
r = sm.OLS(rv.dL, sm.add_constant(rv[['g_pre', 'L0', 'lny0', 'lpop'] + list(R.columns)])).fit(cov_type='HC3')
print(f'C4 reverse check: growth 2018-19 -> readiness gain 2019-25: {r.params.g_pre:+.3f} (p={r.pvalues.g_pre:.3f})')
# C5 is the gain driven by catch-up in the index (regression to the mean)?
print(f'C5 corr(initial L, dL) = {np.corrcoef(dd.L0, dd.dL)[0,1]:+.2f}')
# C6 specification curve
spec = []
for (a0, a1, n0, n1), ex, samp in itertools.product([(2019, 2024, 2019, 2024), (2019, 2025, 2019, 2025), (2020, 2024, 2020, 2024), (2021, 2024, 2021, 2025), (2019, 2024, 2019, 2025)],
                                                    [None, ['covid']], ['all', 'no oil', 'no small']):
    if ex and a0 > 2019: continue
    _, _, rr = growth(a0, a1, n0, n1, extra=ex, samp=samp)
    spec.append(dict(window=f'{a0}-{a1}', covid=bool(ex), sample=samp, N=int(rr.nobs), dL=rr.params.dL, p=rr.pvalues.dL))
S = pd.DataFrame(spec)
print(f'\nC6 specification curve: {len(S)} specifications; dL positive in {(S.dL > 0).mean():.0%}; p<0.05 in {(S.p < .05).mean():.0%}; p<0.10 in {(S.p < .10).mean():.0%}')
print(S.round(4).to_string(index=False))

# ============================================================ D
print('\n' + '=' * 100); print('D. FLATTENING: MODEL OUTPUT, ARTIFACT CHECKS AND GROUP COMPOSITION'); print('=' * 100)
d = frame(2019, 2024); d, C = ctrl(d, 'region+pop')
cut = d.L.quantile(2 / 3); d['top'] = (d.L > cut).astype(float); d['L_top'] = d.L * d.top; d['excess'] = np.maximum(d.L - cut, 0)
r = sm.OLS(d.lgdp, sm.add_constant(d[['L', 'top', 'L_top'] + C])).fit(cov_type='HC3')
print(f'D1 piecewise (cut L={cut:.1f}): N={int(r.nobs)} R2={r.rsquared:.3f}')
print(r.summary2().tables[1].loc[['L', 'top', 'L_top', 'lpop'], ['Coef.', 'Std.Err.', 'P>|z|']].round(4).to_string())
print(f'   lower slope {r.params.L:.4f} ({pct(r.params.L):.0f}%), top slope {r.params.L + r.params.L_top:.4f} ({pct(r.params.L + r.params.L_top):.0f}%)')
gp = r.t_test(f'top + {cut}*L_top = 0'); print(f'   gap between lines at the cut: {float(r.params.top + cut * r.params.L_top):+.3f}, p={float(gp.pvalue):.3f}')
s = sm.OLS(d.lgdp, sm.add_constant(d[['L', 'excess'] + C])).fit(cov_type='HC3')
print(f'D2 continuous spline: lower {pct(s.params.L):.0f}%, top {pct(s.params.L + s.params.excess):.0f}%, p={s.pvalues.excess:.5f}')
nb = sm.OLS(d.lgdp, sm.add_constant(d[['L', 'L_top'] + C])).fit(cov_type='HC3')
print(f'D3 without the Top term (misspecified): lower {pct(nb.params.L):.0f}%, top {pct(nb.params.L + nb.params.L_top):.0f}%, p={nb.pvalues.L_top:.4f}')
for g, sub in d.groupby('top'):
    cc = ['L'] + [c for c in C if c == 'lpop' or sub[c].sum() > 0]
    rr = sm.OLS(sub.lgdp, sm.add_constant(sub[cc])).fit(cov_type='HC3')
    print(f"D4 separate regression, {'top third' if g else 'lower two-thirds'}: N={int(rr.nobs)} slope {rr.params.L:.4f} (SE {rr.bse.L:.4f}) -> {pct(rr.params.L):.0f}%, R2 {rr.rsquared:.3f}")
rel = {}
for g, sub in d.groupby('top'):
    rel[g] = np.mean([float(pd.concat([sub.L, ed(y).L], axis=1).dropna().corr().iloc[0, 1]) for y in [2020, 2021, 2022]])
bl, bt = r.params.L, r.params.L + r.params.L_top
print(f'D5 reliability lower {rel[0]:.3f}, top {rel[1]:.3f}; disattenuated: lower {pct(bl/rel[0]):.0f}%, top {pct(bt/rel[1]):.0f}%')
d['Lavg'] = pd.concat([ed(y).L for y in [2019, 2020, 2021, 2022]], axis=1).mean(axis=1).reindex(d.index)
dd = d.dropna(subset=['Lavg']).copy(); c2 = dd.Lavg.quantile(2 / 3); dd['t'] = (dd.Lavg > c2).astype(float); dd['Lt'] = dd.Lavg * dd.t
r2 = sm.OLS(dd.lgdp, sm.add_constant(dd[['Lavg', 't', 'Lt'] + C])).fit(cov_type='HC3')
print(f'D6 readiness averaged 2019-2022: lower {pct(r2.params.Lavg):.0f}%, top {pct(r2.params.Lavg + r2.params.Lt):.0f}%, p={r2.pvalues.Lt:.5f}')
for g, sub in d.groupby('top'):
    w = sm.OLS(sub.lgdp, sm.add_constant(sub[['L']])).fit()
    print(f"D7 {'top third' if g else 'lower two-thirds'}: N={len(sub)} SD(ln GDP)={sub.lgdp.std():.2f} within-group R2={w.rsquared:.2f} "
          f"Europe={int((sub.region=='Europe').sum())} high income={int((sub.income_group=='High income').sum())}")
