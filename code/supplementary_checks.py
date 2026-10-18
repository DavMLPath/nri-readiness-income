"""
supplementary_checks.py
Reproduces the article numbers that were not produced by nri_pipeline.py, stress_tests.py
or test_controls_all.py:
  S1  indicator codes reassigned across editions (25 of 53, 2021-2025)
  S2  income-inequality indicator vs WDI Gini (r = -0.92)
  S3  unscreened Access in Model 2 (0.0144) and explanatory power of the affordability indicators (85.6%)
  S4  Table 2 of the compact draft: linear Model 1, columns (1)-(3)
  S5  Model 4 with the unscreened Quality of Life sub-index (-0.0088)
  S6  unconditional correlation of Individuals with log Gini (-0.28) and region-exclusion p-values
"""
import io, contextlib, os, re, warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, 'test_controls_all.py')).read().split('# ------------------------------------------------------------------ 0. overlap screen')[0]
with contextlib.redirect_stdout(io.StringIO()):
    exec(src)
pct = lambda b: 100 * (np.exp(10 * b) - 1)
norm = lambda s: re.sub(r'[^a-z0-9]', '', str(s).lower())

hdr('S1  INDICATOR CODES REASSIGNED ACROSS EDITIONS, 2021-2025')
eds = [2021, 2022, 2023, 2024, 2025]
common = sorted(set.intersection(*[set(IND[y].columns) for y in eds]))
changed = [c for c in common if len({norm(IND_NAMES[y].get(c)) for y in eds}) > 1]
print(f'  codes present in all five editions: {len(common)}; codes whose indicator changes: {len(changed)}')

hdr('S2  NRI INCOME-INEQUALITY INDICATOR vs WDI GINI')
gini = GINI[(GINI.year >= 2018) & (GINI.year <= 2024)].groupby('iso3')['gini'].mean()
j = pd.concat([IND[2020]['4.2.3'], gini], axis=1).dropna()
print(f'  r = {j.corr().iloc[0,1]:.3f} (N = {len(j)}; NRI 2020 indicator 4.2.3, Gini averaged 2018-2024)')

hdr('S3  UNSCREENED ACCESS IN MODEL 2 (NRI 2019 -> GDP 2024)')
X19 = IND[2019]
d = d0.copy()
U = orig[SUBS].add_suffix('_u')                      # all twelve 2019 sub-indices as originally constructed (unscreened)
d = d.join(U)
ucols = [c + '_u' for c in SUBS]
r = sm.OLS(d.lgdp, sm.add_constant(d[ucols + BASE])).fit(cov_type='HC3')
print(f'  fully unscreened index: Access {r.params.access_u:.4f} (p = {r.pvalues.access_u:.4f}); '
      f'screened Access: see T_coefficients.csv (Model 2)')
d['afford'] = X19[['1.1.1', '1.1.2']].mean(axis=1).reindex(d.index)
a = sm.OLS(d.lgdp, sm.add_constant(d[['afford'] + BASE])).fit()
print(f'  affordability indicators alone + region + population: R2 = {a.rsquared:.3f}')

hdr('S4  COMPACT DRAFT TABLE 2: LINEAR MODEL 1')
for lab, df, ex in [('(1) region + population, all', d0, []), ('(2) region + population, 110', full, []), ('(3) all controls', full, ALLC)]:
    X = sm.add_constant(df[['L'] + BASE + ex]); o = sm.OLS(df.lgdp, X).fit(); h = sm.OLS(df.lgdp, X).fit(cov_type='HC3')
    print(f'  {lab:32s} N={int(o.nobs)} L={h.params.L:.4f} (SE {h.bse.L:.4f}, p={h.pvalues.L:.4g}) '
          f'{pct(h.params.L):.0f}% per 10 pts; R2={o.rsquared:.3f}; CV R2={cv_r2(df, "lgdp", ["L"] + BASE + ex):.3f}')
b = sm.OLS(d0.lgdp, sm.add_constant(d0[BASE])).fit()
print(f'  region + population only: R2 = {b.rsquared:.3f}')

hdr('S5  MODEL 4 WITH THE UNSCREENED QUALITY OF LIFE SUB-INDEX')
EDS = SPEC['between_editions']
uq = {2019: X19[[c for c in X19.columns if c.startswith('4.2.')]].mean(axis=1)}
uq.update({y: PUBSUB[y]['quality_of_life'] for y in EDS if y != 2019})
S = pd.concat([ed(e)[SUBS] for e in EDS]).groupby(level=0).mean()
S['qol_unscreened'] = pd.concat([uq[e] for e in EDS], axis=1).mean(axis=1)
S['lpop'] = pd.concat([POP[e - 1] for e in EDS], axis=1).mean(axis=1)
g = S.join(meta).join(gini.rename('gini'), how='inner').dropna(subset=SUBS + ['gini', 'lpop', 'region', 'qol_unscreened'])
g['lgini'] = np.log(g.gini)
Rg = regdum(g); g = g.join(Rg)
cu = [c if c != 'quality_of_life' else 'qol_unscreened' for c in SUBS]
r = sm.OLS(g.lgini, sm.add_constant(g[cu + ['lpop'] + list(Rg.columns)])).fit(cov_type='HC3')
print(f'  unscreened Quality of Life: {r.params.qol_unscreened:.4f} (p = {r.pvalues.qol_unscreened:.4g}), N = {int(r.nobs)}, R2 = {r.rsquared:.3f}')

hdr('S6  INDIVIDUALS AND INEQUALITY')
print(f'  unconditional r(Individuals, ln Gini) = {np.corrcoef(g.individuals, g.lgini)[0,1]:.3f}')
for reg in sorted(g.region.unique()):
    s = g[g.region != reg]; Rr = regdum(s)
    rr = sm.OLS(s.lgini, sm.add_constant(pd.concat([s[SUBS + ['lpop']], Rr], axis=1))).fit(cov_type='HC3')
    print(f'  without {reg:15s} N={int(rr.nobs):3d}  Individuals {rr.params.individuals:+.4f} (p = {rr.pvalues.individuals:.3f})')
