"""
test_controls_all.py
Do the main findings survive direct controls for general development?

DECISION RULES (fixed before estimation, 2026-10-02)
  H1 survives   : with ALL controls, readiness terms are jointly significant (p < 0.05)
                  and the linear readiness coefficient stays positive and significant.
  H2 survives   : with ALL controls, Individuals (and its digital component in the split)
                  is positive, p < 0.05, bootstrap 95% CI excludes zero, no leave-one-out sign flips.
  H3 upgraded   : with ALL controls, the slope difference is significant (p < 0.05) in the pooled
                  piecewise model AND remains significant when every control is allowed to act
                  differently in each group (fully interacted model). Otherwise H3 stays descriptive.
  Oster         : recomputed with all controls as the observed set; delta > 1 counts as robust.
  All results with development controls are read as LOWER BOUNDS: several controls are partly
  caused by income ("bad controls"), so coefficients shrink mechanically.

CONTROLS (pre-period averages 2017-2019; if a country has no 2017-2019 value, 2015-2019 is used)
  WDI : tertiary enrolment, urban share, electricity access, life expectancy, investment,
        industry share, natural resource rents
  WGI : government effectiveness, rule of law, regulatory quality, control of corruption
        (2025-revision estimates), combined as their mean = 'institutions'
"""
import io, contextlib, os, warnings, itertools
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, 'nri_pipeline.py')).read().split('# ================================================================== STEP 5')[0]
src = src.replace("LOG = open(os.path.join(OUT_DIR, 'log.txt'), 'w'); sys.stdout = Tee(sys.__stdout__, LOG)", "")
with contextlib.redirect_stdout(io.StringIO()):
    exec(src)
from statsmodels.stats.outliers_influence import variance_inflation_factor as vif
pct = lambda b: 100 * (np.exp(10 * b) - 1)
rng = np.random.default_rng(0)

# ------------------------------------------------------------------ controls
WDI_F = os.environ.get('NRI_CONTROLS', os.path.join(IN_DIR, 'wdi_controls_2015_2025.csv'))
WGI_F = os.environ.get('NRI_WGI', os.path.join(IN_DIR, 'WGI_2026_Governance_Estimates_and_Scores__1996-2025_.xlsx'))
WDI_VARS = ['tertiary_enrol', 'urban_share', 'electricity', 'life_exp', 'investment', 'industry_share', 'resource_rents']
w = pd.read_csv(WDI_F).drop(columns=['country'], errors='ignore')
def preavg(df, cols):
    a = df[(df.year >= 2017) & (df.year <= 2019)].groupby('iso3')[cols].mean()
    b = df[(df.year >= 2015) & (df.year <= 2019)].groupby('iso3')[cols].mean()
    filled = {c: int((a[c].isna() & b[c].reindex(a.index).notna()).sum()) for c in cols}
    return a.combine_first(b), filled
CTL, filled = preavg(w, WDI_VARS)
gl = []
for dim, name in [('ge', 'gov_effectiveness'), ('rl', 'rule_of_law'), ('rq', 'regulatory_quality'), ('cc', 'control_corruption')]:
    g = pd.read_excel(WGI_F, sheet_name=dim)
    g = g.rename(columns={'Economy (code)': 'iso3', 'Year': 'year', 'Governance estimate (approx. -2.5 to +2.5)': name})
    g[name] = pd.to_numeric(g[name], errors='coerce'); gl.append(g[['iso3', 'year', name]])
wg = gl[0]
for g in gl[1:]: wg = wg.merge(g, on=['iso3', 'year'], how='outer')
WGI_VARS = ['gov_effectiveness', 'rule_of_law', 'regulatory_quality', 'control_corruption']
wgi, f2 = preavg(wg, WGI_VARS); filled.update(f2)
CTL = CTL.join(wgi, how='outer'); CTL['institutions'] = CTL[WGI_VARS].mean(axis=1)
print('pre-period fill-ins from 2015-2016 (countries):', {k: v for k, v in filled.items() if v})
print(f"WGI internal consistency: mean pairwise r among 4 dimensions = "
      f"{CTL[WGI_VARS].corr().values[np.triu_indices(4,1)].mean():.3f}")

# ------------------------------------------------------------------ analysis frame
d0 = ed(2019).join(G[2024].rename('lgdp'), how='inner').join(meta).join(POP[2019].rename('lpop')) \
             .dropna(subset=SUBS + ['lgdp', 'lpop', 'region']).join(CTL)
R = regdum(d0); d0 = d0.join(R); BASE = list(R.columns) + ['lpop']
d0['L2'] = d0.L ** 2
CUT = d0.L.quantile(2 / 3); d0['top'] = (d0.L > CUT).astype(float); d0['L_top'] = d0.L * d0.top
X19 = IND[2019]
d0['ind_digital'] = X19[['2.1.1', '2.1.2', '2.1.3', '2.1.6']].mean(axis=1).reindex(d0.index)
d0['ind_education'] = X19[['2.1.4', '2.1.5']].mean(axis=1).reindex(d0.index)
ALLC = WDI_VARS + ['institutions']
print(f'\nModel 1 sample {len(d0)}; dividing line L = {CUT:.1f}')
print('coverage within sample:', d0[ALLC].notna().sum().to_dict())
full = d0.dropna(subset=ALLC)
print(f'complete cases with all controls: {len(full)}  (lost: {", ".join(sorted(d0.index.difference(full.index)))})')
lost = d0.loc[d0.index.difference(full.index)]
print(f'   lost economies by income group: {lost.income_group.value_counts().to_dict()}')

# ------------------------------------------------------------------ 0. overlap screen
hdr('0. OVERLAP SCREEN: controls vs NRI 2019 sub-indices (|r| > 0.80 flagged)')
C = d0[ALLC + SUBS + ['ind_education', 'ind_digital']].corr()
for c in ALLC:
    top = C.loc[c, SUBS + ['ind_education', 'ind_digital']].abs().sort_values(ascending=False).head(2)
    flag = '  <-- overlap' if top.iloc[0] > 0.8 else ''
    print(f"  {c:18s} strongest: {top.index[0]} r={C.loc[c, top.index[0]]:+.2f}, {top.index[1]} r={C.loc[c, top.index[1]]:+.2f}{flag}")
print(f"  correlation of readiness L with institutions: {d0[['L','institutions']].corr().iloc[0,1]:.2f}; with tertiary: {d0[['L','tertiary_enrol']].corr().iloc[0,1]:.2f}")
print(f"  max VIF of readiness with all controls: {max(vif(sm.add_constant(full[['L']+ALLC+BASE]).values, i) for i in [1]):.1f}")

SETS = [('0 region + population', []),
        ('1 + education', ['tertiary_enrol']),
        ('2 + urbanisation, electricity, life expectancy', ['urban_share', 'electricity', 'life_exp']),
        ('3 + investment, industry, resource rents', ['investment', 'industry_share', 'resource_rents']),
        ('4 + institutions', ['institutions']),
        ('5 ALL', ALLC)]

def boot_loo(df, y, cols, term, B=1500):
    X = sm.add_constant(df[cols]); o = sm.OLS(df[y], X).fit()
    bs = [sm.OLS(df[y].iloc[i], X.iloc[i]).fit().params[term] for i in [rng.integers(0, len(df), len(df)) for _ in range(B)]]
    jk = [sm.OLS(df.drop(index=i)[y], X.drop(index=i)).fit().params[term] for i in df.index]
    return np.percentile(bs, [2.5, 97.5]), int(sum(np.sign(v) != np.sign(o.params[term]) for v in jk))

# ------------------------------------------------------------------ A. H1
hdr('A. H1  LEVEL ASSOCIATION WITH PROGRESSIVE CONTROLS')
rows = []
for name, ex in SETS:
    s = d0.dropna(subset=ex) if ex else d0
    lin = sm.OLS(s.lgdp, sm.add_constant(s[['L'] + BASE + ex])).fit(cov_type='HC3')
    lin_same = sm.OLS(s.lgdp, sm.add_constant(s[['L'] + BASE])).fit(cov_type='HC3')
    q = sm.OLS(s.lgdp, sm.add_constant(s[['L', 'L2'] + BASE + ex])).fit(cov_type='HC3')
    jt = q.wald_test(np.eye(len(q.params))[[1, 2]], scalar=True, use_f=True)
    base = sm.OLS(s.lgdp, sm.add_constant(s[BASE + ex])).fit()
    rows.append(dict(spec=name, N=int(lin.nobs), L_same_sample=round(lin_same.params.L, 4), L_with_controls=round(lin.params.L, 4),
                     p=lin.pvalues.L, retained=f"{100*lin.params.L/lin_same.params.L:.0f}%", L2_p=q.pvalues.L2,
                     joint_p=float(jt.pvalue), R2_controls=round(base.rsquared, 3), R2_with_L=round(q.rsquared, 3)))
A = pd.DataFrame(rows); print(A.to_string(index=False))
lo, fl = boot_loo(full, 'lgdp', ['L'] + BASE + ALLC, 'L')
print(f'  all controls, linear L: bootstrap 95% CI [{lo[0]:.4f}, {lo[1]:.4f}], leave-one-out sign flips {fl}')
print(f'  per 10 points with all controls: {pct(A.iloc[-1].L_with_controls):.0f}% (vs {pct(A.iloc[-1].L_same_sample):.0f}% same sample without)')

# Oster with the full control set
short = sm.OLS(full.lgdp, sm.add_constant(full[['L']])).fit(); long = sm.OLS(full.lgdp, sm.add_constant(full[['L'] + BASE + ALLC])).fit()
bt, rt, bd, rd = short.params.L, short.rsquared, long.params.L, long.rsquared
for rmax in [min(1.0, 1.3 * rd), 1.0]:
    delta = bd * (rd - rt) / ((bt - bd) * (rmax - rd))
    bstar = bd - (bt - bd) * (rmax - rd) / (rd - rt)
    print(f'  Oster (all controls): beta {bt:.4f} (R2 {rt:.3f}) -> {bd:.4f} (R2 {rd:.3f}); Rmax {rmax:.3f}: delta = {delta:.2f}; bias-adjusted beta (delta=1) = {bstar:.4f}')

# ------------------------------------------------------------------ B. H2
hdr('B. H2  INDIVIDUALS (AND ITS DIGITAL COMPONENT) WITH PROGRESSIVE CONTROLS')
rows = []
others = [s for s in SUBS if s != 'individuals']
for name, ex in SETS:
    s = d0.dropna(subset=ex + ['ind_digital', 'ind_education']) if ex else d0.dropna(subset=['ind_digital', 'ind_education'])
    r = sm.OLS(s.lgdp, sm.add_constant(s[SUBS + BASE + ex])).fit(cov_type='HC3')
    r2 = sm.OLS(s.lgdp, sm.add_constant(s[others + ['ind_digital', 'ind_education'] + BASE + ex])).fit(cov_type='HC3')
    rows.append(dict(spec=name, N=int(r.nobs), individuals=round(r.params.individuals, 4), p_ind=round(r.pvalues.individuals, 4),
                     digital=round(r2.params.ind_digital, 4), p_dig=round(r2.pvalues.ind_digital, 4),
                     education=round(r2.params.ind_education, 4), p_edu=round(r2.pvalues.ind_education, 4)))
Bt = pd.DataFrame(rows); print(Bt.to_string(index=False))
f2 = full.dropna(subset=['ind_digital', 'ind_education'])
lo, fl = boot_loo(full, 'lgdp', SUBS + BASE + ALLC, 'individuals')
print(f'  all controls, Individuals: bootstrap 95% CI [{lo[0]:.4f}, {lo[1]:.4f}], sign flips {fl}')
lo, fl = boot_loo(f2, 'lgdp', others + ['ind_digital', 'ind_education'] + BASE + ALLC, 'ind_digital')
print(f'  all controls, digital component: bootstrap 95% CI [{lo[0]:.4f}, {lo[1]:.4f}], sign flips {fl}')
r = sm.OLS(full.lgdp, sm.add_constant(full[SUBS + BASE + ALLC])).fit(cov_type='HC3')
print('  other sub-indices significant at 5% with all controls:', [s for s in SUBS if s != 'individuals' and r.pvalues[s] < .05])

# ------------------------------------------------------------------ C. H3
hdr('C. H3  DIFFERENCE ACROSS READINESS GROUPS WITH PROGRESSIVE CONTROLS')
rows = []
for name, ex in SETS:
    s = d0.dropna(subset=ex) if ex else d0
    r0 = sm.OLS(s.lgdp, sm.add_constant(s[['L', 'top', 'L_top'] + BASE])).fit(cov_type='HC3')
    r1 = sm.OLS(s.lgdp, sm.add_constant(s[['L', 'top', 'L_top'] + BASE + ex])).fit(cov_type='HC3')
    rows.append(dict(spec=name, N=int(r1.nobs), same_lower=round(pct(r0.params.L)), same_top=round(pct(r0.params.L + r0.params.L_top)),
                     same_p=round(r0.pvalues.L_top, 4), ctl_lower=round(pct(r1.params.L)), ctl_top=round(pct(r1.params.L + r1.params.L_top)),
                     ctl_p=round(r1.pvalues.L_top, 4)))
Ct = pd.DataFrame(rows); print(Ct.to_string(index=False))
# fully interacted: every control (and region, population) allowed to differ by group
s = full.copy()
inter = []
for c in ALLC + BASE:
    s[c + '_x_top'] = s[c] * s.top; inter.append(c + '_x_top')
keep = [c for c in inter if s[c].std() > 0]
rf = sm.OLS(s.lgdp, sm.add_constant(s[['L', 'top', 'L_top'] + BASE + ALLC + keep])).fit(cov_type='HC3')
print(f"  fully interacted (N={int(rf.nobs)}): lower {pct(rf.params.L):.0f}%, top {pct(rf.params.L + rf.params.L_top):.0f}%, difference p = {rf.pvalues.L_top:.4f}")
for g, sub in full.groupby('top'):
    cc = ['L', 'lpop'] + ALLC + [c for c in R.columns if sub[c].sum() > 0]
    rr = sm.OLS(sub.lgdp, sm.add_constant(sub[cc])).fit(cov_type='HC3')
    print(f"  separate regression, {'top third' if g else 'lower two-thirds'} (N={int(rr.nobs)}, k={len(cc)}): {pct(rr.params.L):.0f}% per 10 points (p={rr.pvalues.L:.4f})")
for g, sub in full.groupby('top'):
    r = sm.OLS(sub.L, sm.add_constant(sub[ALLC])).fit()
    print(f"  development controls explain {r.rsquared:.0%} of readiness in the {'top third' if g else 'lower two-thirds'}")

# ------------------------------------------------------------------ verdicts
hdr('VERDICTS AGAINST THE DECISION RULES SPECIFIED BEFORE ESTIMATION')
a = A.iloc[-1]; b = Bt.iloc[-1]; c = Ct.iloc[-1]
print(f"  H1: joint p = {a.joint_p:.4g}, linear L = {a.L_with_controls} (p = {a.p:.4g}) -> {'SURVIVES' if a.joint_p < .05 and a.p < .05 and a.L_with_controls > 0 else 'DOES NOT SURVIVE'}")
print(f"  H2: Individuals p = {b.p_ind}, digital p = {b.p_dig} -> see bootstrap/LOO lines above")
print(f"  H3: pooled p = {c.ctl_p}, fully interacted p = {rf.pvalues.L_top:.4f} -> {'UPGRADED' if c.ctl_p < .05 and rf.pvalues.L_top < .05 else 'STAYS DESCRIPTIVE'}")
for t, df_ in [('H1', A), ('H2', Bt), ('H3', Ct)]:
    df_.to_csv(os.path.join(OUT_DIR, 'tables', f'T_controls_{t}.csv'), index=False)

# ------------------------------------------------------------------ POST HOC (not specified in advance)
hdr('POST HOC (NOT SPECIFIED IN ADVANCE): all controls except urbanisation, electricity, life expectancy')
print('  Motivation: that block produced nearly all the attenuation, is the most plausibly caused by income,')
print('  and correlates 0.72-0.88 with the digital component of Individuals.')
NOB2 = ['tertiary_enrol', 'investment', 'industry_share', 'resource_rents', 'institutions']
s = d0.dropna(subset=NOB2 + ['ind_digital', 'ind_education'])
same = sm.OLS(s.lgdp, sm.add_constant(s[['L'] + BASE])).fit(cov_type='HC3')
r = sm.OLS(s.lgdp, sm.add_constant(s[['L'] + BASE + NOB2])).fit(cov_type='HC3')
print(f"  H1 linear L {r.params.L:.4f} (p={r.pvalues.L:.2e}), retained {100*r.params.L/same.params.L:.0f}%, {pct(r.params.L):.0f}% per 10 points (N={int(r.nobs)})")
r3 = sm.OLS(s.lgdp, sm.add_constant(s[others + ['ind_digital', 'ind_education'] + BASE + NOB2])).fit(cov_type='HC3')
print(f"  H2 digital {r3.params.ind_digital:.4f} (p={r3.pvalues.ind_digital:.4f}); education {r3.params.ind_education:.4f} (p={r3.pvalues.ind_education:.4f})")
r4 = sm.OLS(s.lgdp, sm.add_constant(s[['L', 'top', 'L_top'] + BASE + NOB2])).fit(cov_type='HC3')
print(f"  H3 lower {pct(r4.params.L):.0f}%, top {pct(r4.params.L + r4.params.L_top):.0f}%, p={r4.pvalues.L_top:.4f}")
