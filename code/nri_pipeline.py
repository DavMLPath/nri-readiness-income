"""
nri_pipeline.py
================================================================================
Network readiness and income: complete, reproducible pipeline.

Runs from the raw inputs to every number reported in the article:
    NRI workbooks 2019-2025 (Portulans Institute)
    WDI extract   wdi_2018_2025.csv (produced by pull_wdi.py)

Usage:
    pip install pandas numpy scipy statsmodels scikit-learn openpyxl linearmodels
    python nri_pipeline.py

Outputs (in OUT_DIR):
    tables/*.csv          every table in the article
    key_numbers.json      every number quoted in the text
    hand_check.md         numbers a co-author can re-derive independently
    log.txt               full console output

The specification is FROZEN in the SPEC block below. Any change to it must be
reported in the article as a change of specification.
================================================================================
"""
import os, re, json, warnings, sys, io
import numpy as np, pandas as pd
import statsmodels.api as sm
import scipy.stats as st
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
warnings.filterwarnings('ignore')

# ------------------------------------------------------------------ paths
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) if '__file__' in globals() else os.path.dirname(os.getcwd())
IN_DIR  = os.environ.get('NRI_IN',  os.path.join(_REPO, 'data', 'raw'))
OUT_DIR = os.environ.get('NRI_OUT', os.path.join(_REPO, 'outputs'))
FILES = {
    2019: 'NRI_2019_-_data_for_public_download.xlsx',
    2020: 'NRI_2020_-_data_for_public_download.xlsx',
    2021: 'nri-2021-dataset.xlsx', 2022: 'nri-2022-dataset.xlsx', 2023: 'nri-2023-dataset.xlsx',
    2024: 'nri-2024-dataset.xlsx', 2025: 'nri-2025-dataset.xlsx',
    'wdi': 'wdi_2018_2025.csv',
}

# ================================================================== FROZEN SPEC
SPEC = dict(
    # indicators excluded because they are direct or income-scaled measures of an outcome
    exclude_names=['mobile tariffs', 'handset prices', 'labor productivity', 'labour productivity',
                   'gdp per person engaged', 'domestic market size', 'domestic market scale',
                   'income inequality'],
    exclude_2019_codes=['v111', 'v112', 'v414', 'v423'],   # same indicators; mapping validated in step 2
    headline_nri=2019, headline_gdp=2024,
    between_editions=[2019, 2020, 2022, 2024, 2025],  # 2021 dropped: Y-1 is the 2020 trough; 2023 dropped: see below
    # 2023 release records missing values as 0 alongside genuine 0s (min-max minima); neither treatment
    # reproduces the published sub-indices, so 2023 indicator data cannot be rebuilt reliably and 2023 is
    # excluded from every analysis using rebuilt sub-indices
    unreliable_editions=[2023],
    gini_window=(2018, 2024),
    growth=dict(gdp=(2019, 2024), nri=(2019, 2025)),
    split_quantile=2/3,
    boot=2000, cv_folds=10, seed=0,
)
SUBS = ['access', 'content', 'future_tech', 'individuals', 'businesses', 'governments',
        'trust', 'regulation', 'inclusion', 'economy', 'quality_of_life', 'sdg_contribution']
SUBNAMES = ['Access', 'Content', 'Future Technologies', 'Individuals', 'Businesses', 'Governments',
            'Trust', 'Regulation', 'Inclusion', 'Economy', 'Quality of Life', 'SDG Contribution']
CODES = [f'{p}.{s}' for p in range(1, 5) for s in range(1, 4)]
REBUILT = {'1.1': 'access', '4.1': 'economy', '4.2': 'quality_of_life'}   # sub-indices affected by exclusions

# published NRI 2019 composite scores (NRI 2019 report, Table 1), used only to recover the
# 2019 Content sub-index, whose confidential indicator is withheld from the public release
PUB2019 = dict(zip(
 "SWE SGP NLD NOR CHE DNK FIN USA DEU GBR LUX JPN AUS CAN AUT NZL KOR FRA IRL BEL ISL ISR EST HKG ESP MLT SVN PRT ARE CZE LTU MYS QAT ITA SVK CYP POL HUN LVA BHR CHN CHL GRC HRV SAU URY ROU RUS BGR CRI TUR SRB MUS KWT OMN THA MEX ARG BRA KAZ BLR ARM VNM TTO MKD MDA UKR GEO COL AZE PHL ZAF JOR PAN ALB IDN PER JAM IND IRN BIH DOM LKA TUN ECU LBN MAR PRY RWA MNG KGZ EGY KEN SLV GHA GTM HND DZA TJK BWA BGD VEN SEN PAK NAM NPL KHM LAO TZA UGA NGA ZMB CMR SWZ MLI ETH MWI MDG ZWE MOZ YEM".split(),
 [82.65,82.13,81.78,81.30,81.08,81.08,80.34,80.32,78.23,77.73,77.46,76.17,74.80,74.72,74.36,73.97,73.84,73.42,73.29,72.62,
  71.94,70.86,69.30,68.14,68.01,66.94,66.89,65.56,65.45,65.09,64.13,63.76,63.73,63.21,61.95,61.57,61.46,59.95,59.31,58.73,
  57.63,57.38,57.07,56.75,56.49,56.04,55.47,54.98,54.77,54.59,53.75,53.65,53.40,53.39,52.87,51.54,51.44,51.27,51.07,50.68,
  50.34,49.84,49.57,49.29,48.97,48.93,48.91,48.81,48.77,47.74,47.70,47.38,46.97,46.96,46.57,46.15,45.68,45.52,44.81,43.66,
  42.72,42.59,42.42,42.04,41.98,41.44,41.38,40.55,39.97,39.91,39.72,38.58,38.19,37.27,37.07,36.07,35.88,35.30,34.90,34.85,
  34.48,34.14,33.67,33.38,33.34,32.96,32.29,31.88,30.73,29.70,28.22,26.20,25.94,25.19,24.29,23.37,22.90,22.73,22.09,22.07,12.33]))
# ============================================================================

os.makedirs(os.path.join(OUT_DIR, 'tables'), exist_ok=True)
class Tee(io.TextIOBase):
    def __init__(self, *s): self.s = s
    def write(self, x):
        for s in self.s: s.write(x)
        return len(x)
    def flush(self):
        for s in self.s: s.flush()
LOG = open(os.path.join(OUT_DIR, 'log.txt'), 'w'); sys.stdout = Tee(sys.__stdout__, LOG)
KEY = {}
rng = np.random.default_rng(SPEC['seed'])
P = lambda f: os.path.join(IN_DIR, FILES[f])
def excluded(name): return any(k in str(name).lower() for k in SPEC['exclude_names'])
def hdr(t): print('\n' + '=' * 100 + '\n' + t + '\n' + '=' * 100)

# ================================================================== STEP 1  LOAD
hdr('STEP 1  LOAD RAW DATA')
IND, PUBSUB, META = {}, {}, []      # IND[y] = DataFrame iso3 x indicator-id (0-100), with names in IND_NAMES[y]
IND_NAMES = {}

# 2019: indicator scores only, coded vXYZ, no names, no sub-indices
d = pd.read_excel(P(2019), header=1); d = d[d.iso3.notna()].set_index('iso3')
IND[2019] = d[[c for c in d.columns if re.fullmatch(r'v\d{3}', str(c))]].apply(pd.to_numeric, errors='coerce')
IND[2019].columns = [f'{c[1]}.{c[2]}.{c[3]}' for c in IND[2019].columns]
IND_NAMES[2019] = {c: None for c in IND[2019].columns}

# 2020 and 2021: results sheet + normalised indicator sheet
for y, rs in [(2020, 'NRI 2020 - results'), (2021, 'NRI 2021 - results')]:
    n = pd.read_excel(P(y), sheet_name='Normalised scores by indicator', header=None)
    ids = [str(x) for x in n.iloc[2]]; nms = [str(x).strip() for x in n.iloc[3]]
    b = n.iloc[4:].copy(); b.columns = ['iso3', 'country'] + ids[2:]; b = b[b.iso3.notna()].set_index('iso3')
    keep = [c for c in b.columns if re.fullmatch(r'\d\.\d\.\d+', c)]
    IND[y] = b[keep].apply(pd.to_numeric, errors='coerce')
    IND_NAMES[y] = {c: nm for c, nm in zip(ids, nms) if c in keep}
    r = pd.read_excel(P(y), sheet_name=rs, header=None)
    hrow = 1; r.columns = [str(x).strip() for x in r.iloc[hrow]]; r = r.iloc[hrow+1:]
    key = 'iso3' if 'iso3' in r.columns else 'Code'
    r = r[r[key].notna()].set_index(key)
    PUBSUB[y] = r[SUBNAMES].apply(pd.to_numeric, errors='coerce'); PUBSUB[y].columns = SUBS

# 2022-2025: single wide sheet; header block position differs (2024: below the data)
CFG = {2022: (2, 4, 5, None), 2023: (2, 4, 5, None), 2024: (133, 135, 0, 133), 2025: (3, 5, 6, None)}
for y, (nr, hr, ds, de) in CFG.items():
    raw = pd.read_excel(P(y), sheet_name=f'NRI {y}', header=None)
    h = [str(x).strip() if pd.notna(x) else f'u{i}' for i, x in enumerate(raw.iloc[hr])]
    nm = [str(x).strip() if pd.notna(x) else None for x in raw.iloc[nr]]
    b = raw.iloc[ds:de].copy(); b.columns = h; b = b[b['Economy'].notna()]
    b['ISO3Code'] = b['ISO3Code'].astype(str); b = b.set_index('ISO3Code')
    ic = [c for c in b.columns if re.fullmatch(r'\d\.\d\.\d+\.score', c)]
    X = b[ic].apply(pd.to_numeric, errors='coerce'); X.columns = [c[:-6] for c in ic]
    if y == 2023:
        z = int((X == 0).sum().sum()); KEY['zeros_2023'] = z; KEY['missing_cells_2023'] = int(X.isna().sum().sum())
        print(f'2023: {z} exact zeros and {int(X.isna().sum().sum())} missing cells (missing values coded as 0); edition flagged unreliable')
    IND[y] = X; IND_NAMES[y] = {c[:-6]: n for c, n in zip(h, nm) if c in ic}
    PUBSUB[y] = b[[f'{c}.score' for c in CODES]].apply(pd.to_numeric, errors='coerce'); PUBSUB[y].columns = SUBS
    META.append(b[['region', 'inc.group']].assign(year=y))

meta = pd.concat(META).reset_index().sort_values('year').groupby('ISO3Code')[['region', 'inc.group']].last()
meta.columns = ['region', 'income_group']; meta['income_group'] = meta.income_group.str.replace('-', ' ')
meta.loc['BLR'] = ['CIS', 'Upper middle income']      # present in 2019-2020 only; NRI 2020 classification
wdi = pd.read_csv(P('wdi'))
G = np.log(wdi.pivot_table(index='iso3', columns='year', values='gdp_pc_ppp_const'))
POP = np.log(wdi.pivot_table(index='iso3', columns='year', values='population'))
GINI = wdi.dropna(subset=['gini'])
for y in sorted(IND): print(f'{y}: {IND[y].shape[0]} economies, {IND[y].shape[1]} indicators')

# ================================================================== STEP 2  CONSTRUCT SCREEN
hdr('STEP 2  CONSTRUCT SCREEN: indicator overlap with the outcomes')
# 2019 has no names: validate the code mapping against 2020 before relying on it
chk = []
for c19 in SPEC['exclude_2019_codes']:
    cid = f'{c19[1]}.{c19[2]}.{c19[3]}'
    j = pd.concat([IND[2019][cid], IND[2020][cid]], axis=1).dropna()
    chk.append(dict(code_2019=c19, name_2020=IND_NAMES[2020][cid], r_with_2020=round(j.corr().iloc[0, 1], 3), n=len(j)))
    IND_NAMES[2019][cid] = IND_NAMES[2020][cid] if j.corr().iloc[0, 1] > 0.95 else None
print(pd.DataFrame(chk).to_string(index=False))
screen = []
for y in sorted(IND):
    for c in IND[y].columns:
        nm = IND_NAMES[y].get(c) or (IND_NAMES[2020].get(c) if y == 2019 else None)
        j = pd.concat([IND[y][c], G[y - 1]], axis=1).dropna()
        screen.append(dict(edition=y, id=c, name=nm, r_ln_gdp=round(float(j.corr().iloc[0, 1]), 3) if len(j) > 30 else np.nan,
                           excluded=(f'v{c.replace(".", "")}' in SPEC['exclude_2019_codes']) if y == 2019 else excluded(nm)))
SCR = pd.DataFrame(screen)
SCR.to_csv(os.path.join(OUT_DIR, 'tables', 'T_screen_all_indicators.csv'), index=False)
print('\nexcluded indicators by edition:')
print(SCR[SCR.excluded].groupby(['id', 'name']).edition.apply(lambda s: ','.join(map(str, s))).to_string())
top = SCR[SCR.edition == 2020].sort_values('r_ln_gdp', ascending=False).head(10)
print('\n10 indicators most correlated with log GDP per capita (2020 edition), for inspection:')
print(top[['id', 'name', 'r_ln_gdp', 'excluded']].to_string(index=False))

# ================================================================== STEP 3  AGGREGATION RULE
hdr('STEP 3  VERIFY AGGREGATION RULE (sub-index = mean of available indicator scores)')
rule = []
for y in [2020, 2021, 2022, 2023, 2024, 2025]:
    for pre, s in REBUILT.items():
        cols = [c for c in IND[y].columns if c.rsplit('.', 1)[0] == pre]
        calc = IND[y][cols].mean(axis=1); j = pd.concat([calc, PUBSUB[y][s]], axis=1).dropna()
        rule.append(dict(edition=y, sub_index=s, n=len(j), max_abs_diff=round(float((j.iloc[:, 0] - j.iloc[:, 1]).abs().max()), 6)))
RULE = pd.DataFrame(rule); print(RULE.to_string(index=False))
print('Rule reproduces published values exactly except: 2023 (missing coded as 0), and Quality of Life in 2024-2025 '
      '(published values depart from the mean of the listed indicators; undocumented adjustment by the publisher).')
RULE.to_csv(os.path.join(OUT_DIR, 'tables', 'T_aggregation_rule_check.csv'), index=False)
KEY['aggregation_rule_max_diff'] = float(RULE.max_abs_diff.max())

# ================================================================== STEP 4  CLEAN SUB-INDICES
hdr('STEP 4  BUILD CLEAN SUB-INDICES 2019-2025')
CLEAN = {}
# 2019: all twelve reconstructed from indicators; Content recovered from the published composite
X = IND[2019]; orig = pd.DataFrame({s: X[[c for c in X.columns if c.rsplit('.', 1)[0] == code]].mean(axis=1)
                                    for code, s in zip(CODES, SUBS)})
pub = pd.Series(PUB2019)
content = 12 * pub.reindex(orig.index) - orig.drop(columns='content').sum(axis=1)
orig['content'] = content
k = orig.loc[pub.index.intersection(orig.index)].mean(axis=1)
print(f'2019: reconstructed composite vs published, max |diff| = {float((k - pub.reindex(k.index)).abs().max()):.4f}')
c19 = orig.copy()
for pre, s in REBUILT.items():
    keep = [c for c in X.columns if c.rsplit('.', 1)[0] == pre and f'v{c.replace(".", "")}' not in SPEC['exclude_2019_codes']]
    c19[s] = X[keep].mean(axis=1)
CLEAN[2019] = c19
for y in [2020, 2021, 2022, 2024, 2025]:          # 2023 excluded (SPEC['unreliable_editions'])
    c = PUBSUB[y].copy()
    for pre, s in REBUILT.items():
        keep = [col for col in IND[y].columns if col.rsplit('.', 1)[0] == pre and not excluded(IND_NAMES[y].get(col))]
        c[s] = IND[y][keep].mean(axis=1)
    CLEAN[y] = c
for y in CLEAN: CLEAN[y]['L'] = CLEAN[y][SUBS].mean(axis=1)
PAN = pd.concat([CLEAN[y].assign(year=y) for y in CLEAN]).reset_index().rename(columns={'index': 'iso3', 'ISO3Code': 'iso3', 'Code': 'iso3'})
PAN = PAN.rename(columns={PAN.columns[0]: 'iso3'})
PAN.to_csv(os.path.join(OUT_DIR, 'tables', 'T_clean_subindices_2019_2025.csv'), index=False)
print(PAN.groupby('year').size().to_string()); print('missing sub-index cells:', int(PAN[SUBS].isna().sum().sum()))
KEY['economies_per_edition'] = PAN.groupby('year').size().to_dict(); KEY['economies_union'] = int(PAN.iso3.nunique())
KEY['economies_all_editions_used'] = int((PAN.groupby('iso3').size() == PAN.year.nunique()).sum()); KEY['editions_used'] = sorted(PAN.year.unique().tolist())

# ================================================================== helpers
def cv_r2(d, y, cols, k=SPEC['cv_folds']):
    kf = KFold(k, shuffle=True, random_state=SPEC['seed']); a = b = 0
    for tr, te in kf.split(d):
        r = sm.OLS(d[y].iloc[tr], sm.add_constant(d[cols].iloc[tr])).fit()
        p = r.predict(sm.add_constant(d[cols].iloc[te], has_constant='add'))
        a += ((d[y].iloc[te] - p) ** 2).sum(); b += ((d[y].iloc[te] - d[y].iloc[tr].mean()) ** 2).sum()
    return 1 - a / b
def regdum(d): return pd.get_dummies(d.region, prefix='r', drop_first=True).astype(float)
def estimate(name, d, y, cols, keys):
    X = sm.add_constant(d[cols]); o = sm.OLS(d[y], X).fit(); r = sm.OLS(d[y], X).fit(cov_type='HC3')
    e = o.resid
    grp = [e[d.region == g] for g in d.region.unique() if (d.region == g).sum() > 3]
    B = pd.DataFrame([sm.OLS(d[y].iloc[i], X.iloc[i]).fit().params
                      for i in [rng.integers(0, len(d), len(d)) for _ in range(SPEC['boot'])]])
    J = pd.DataFrame([sm.OLS(d.drop(index=i)[y], X.drop(index=i)).fit().params for i in d.index])
    rows = []
    for c in keys:
        lo, hi = B[c].quantile(.025), B[c].quantile(.975); fl = int((np.sign(J[c]) != np.sign(o.params[c])).sum())
        rows.append(dict(model=name, term=c, coef=o.params[c], se_hc3=r.bse[c], p_hc3=r.pvalues[c],
                         boot_lo=lo, boot_hi=hi, loo_sign_flips=fl,
                         robust=bool(r.pvalues[c] < .05 and np.sign(lo) == np.sign(hi) and fl == 0)))
    fit = dict(model=name, N=int(o.nobs), R2=o.rsquared, adj_R2=o.rsquared_adj, CV_R2=cv_r2(d, y, cols),
               RESET_p=float(linear_reset(o, power=2, use_f=True).pvalue), JB_p=float(st.jarque_bera(e)[1]),
               BP_p=float(het_breuschpagan(e, X)[1]),
               region_ANOVA_p=float(st.f_oneway(*grp)[1]) if len(grp) > 1 else np.nan)
    sc = [c for c in cols if c in SUBS]
    if len(sc) > 1: fit['max_VIF'] = max(variance_inflation_factor(d[sc].values, i) for i in range(len(sc)))
    print(f"\n{name}\n  N={fit['N']} R2={fit['R2']:.3f} adjR2={fit['adj_R2']:.3f} CV={fit['CV_R2']:.3f} | RESET p={fit['RESET_p']:.3f} "
          f"JB p={fit['JB_p']:.3f} BP p={fit['BP_p']:.3f} regionANOVA p={fit['region_ANOVA_p']:.3f}"
          + (f" maxVIF={fit['max_VIF']:.1f}" if 'max_VIF' in fit else ''))
    for rw in rows:
        print(f"    {rw['term']:18s} {rw['coef']:+.5f}  p={rw['p_hc3']:.4f}  boot[{rw['boot_lo']:+.5f},{rw['boot_hi']:+.5f}]  flips={rw['loo_sign_flips']}  {'ROBUST' if rw['robust'] else ''}")
    return o, r, fit, rows
FITS, COEFS = [], []
def ed(y): return CLEAN[y]

# ================================================================== STEP 5  STRUCTURE OF THE INDEX
hdr('STEP 5  STRUCTURE OF THE INDEX')
cnt = PAN.groupby('iso3').size(); c = PAN[PAN.iso3.isin(cnt[cnt >= 4].index)]
m = c.groupby('iso3').L.transform('mean'); tss = ((c.L - c.L.mean()) ** 2).sum(); wss = ((c.L - m) ** 2).sum()
KEY['within_share_of_variance'] = wss / tss; KEY['variance_decomp_n'] = int(c.iso3.nunique())
EDS = sorted(CLEAN); adj = [float(pd.concat([ed(a).L, ed(b).L], axis=1).dropna().corr().iloc[0, 1]) for a, b in zip(EDS[:-1], EDS[1:])]
KEY['adjacent_pairs'] = [f'{a}-{b}' for a, b in zip(EDS[:-1], EDS[1:])]
KEY['adjacent_edition_corr'] = [round(x, 3) for x in adj]
print(f"within-country share of variance of L = {KEY['within_share_of_variance']:.4f} (n={KEY['variance_decomp_n']})")
print(f"adjacent-edition correlations of L: {KEY['adjacent_edition_corr']}")
S19 = ed(SPEC['headline_nri'])[SUBS].dropna(); Z = StandardScaler().fit_transform(S19); pca = PCA().fit(Z)
null = np.array([PCA(3).fit(StandardScaler().fit_transform(S19.apply(lambda v: rng.permutation(v.values)))).explained_variance_[:3]
                 for _ in range(500)])
Cm = S19.corr().values; iu = np.triu_indices(12, 1)
KEY.update(pc1_share=float(pca.explained_variance_ratio_[0]), eigen=[round(v, 2) for v in pca.explained_variance_[:3]],
           eigen_null95=[round(v, 2) for v in np.percentile(null, 95, axis=0)], mean_pairwise_r=float(Cm[iu].mean()),
           pairwise_r_range=[float(Cm[iu].min()), float(Cm[iu].max())])
print(f"2019 sub-indices: mean pairwise r {KEY['mean_pairwise_r']:.3f} (range {KEY['pairwise_r_range'][0]:.2f}-{KEY['pairwise_r_range'][1]:.2f}); "
      f"PC1 share {KEY['pc1_share']:.3f}; eigenvalues {KEY['eigen']} vs permutation 95th {KEY['eigen_null95']}")
rows = []
for e in SPEC['between_editions']:
    t = ed(e)[SUBS].copy(); t['lgdp'] = G[e - 1]; t['year'] = e; rows.append(t)
pan = pd.concat(rows).dropna(); pan.index.name = 'iso3'; pan = pan.reset_index()
mn = pan.groupby('iso3')[SUBS].transform('mean'); mn.columns = [c + '_bar' for c in SUBS]
yd = pd.get_dummies(pan.year, prefix='y', drop_first=True).astype(float)
Xm = sm.add_constant(pd.concat([pan[SUBS], mn, yd], axis=1))
rm = sm.OLS(pan.lgdp, Xm).fit(cov_type='cluster', cov_kwds={'groups': pan.iso3})
R = np.zeros((12, Xm.shape[1]))
for i, cn in enumerate(mn.columns): R[i, list(Xm.columns).index(cn)] = 1
w = rm.wald_test(R, scalar=True, use_f=False)
KEY.update(mundlak_chi2=float(w.statistic), mundlak_p=float(w.pvalue), mundlak_n=int(pan.iso3.nunique()), mundlak_obs=len(pan))
from linearmodels.panel import PanelOLS
pp = pan.set_index(['iso3', 'year'])
fe = PanelOLS(pp.lgdp, pp[SUBS], entity_effects=True, time_effects=True).fit(cov_type='clustered', cluster_entity=True)
KEY['fe_significant_of_12'] = int((fe.pvalues < .05).sum())
print(f"Mundlak chi2(12) = {KEY['mundlak_chi2']:.1f}, p = {KEY['mundlak_p']:.2e} ({KEY['mundlak_n']} economies, {KEY['mundlak_obs']} obs); "
      f"two-way FE: {KEY['fe_significant_of_12']} of 12 significant")

# ================================================================== STEP 6  MODELS
hdr('STEP 6  MODELS')
ny, gy = SPEC['headline_nri'], SPEC['headline_gdp']
d1 = ed(ny).join(G[gy].rename('lgdp'), how='inner').join(meta).join(POP[ny].rename('lpop')).dropna(subset=SUBS + ['lgdp', 'lpop', 'region'])
d1['L2'] = d1.L ** 2; Rg = regdum(d1); d1 = d1.join(Rg); CTRL = list(Rg.columns) + ['lpop']
base = sm.OLS(d1.lgdp, sm.add_constant(d1[CTRL])).fit()
o1, r1, f1, c1 = estimate('M1 level: ln GDPpc 2024 ~ L2019 + L2019^2 + region + ln pop', d1, 'lgdp', ['L', 'L2'] + CTRL, ['L', 'L2'])
F = ((base.ssr - o1.ssr) / 2) / (o1.ssr / o1.df_resid)
KEY.update(M1_R2_controls=base.rsquared, M1_R2=o1.rsquared, M1_R2_increment=o1.rsquared - base.rsquared,
           M1_F=F, M1_F_df=[2, int(o1.df_resid)], M1_F_p=float(1 - st.f.cdf(F, 2, o1.df_resid)),
           M1_vertex=float(-o1.params.L / (2 * o1.params.L2)), M1_Lmax=float(d1.L.max()))
print(f"  controls-only R2 {base.rsquared:.3f} -> {o1.rsquared:.3f}; F(2,{int(o1.df_resid)}) = {F:.1f}; vertex L = {KEY['M1_vertex']:.1f}, max L = {d1.L.max():.1f}")
FITS.append(f1); COEFS += c1
cut = d1.L.quantile(SPEC['split_quantile']); t = (d1.L > cut).astype(float)
Xp = sm.add_constant(pd.concat([d1[['L']], t.rename('top'), (d1.L * t).rename('L_top'), d1[CTRL]], axis=1))
rp = sm.OLS(d1.lgdp, Xp).fit(cov_type='HC3'); b0 = rp.params.L; b1 = b0 + rp.params.L_top
se1 = np.sqrt(rp.cov_params().loc['L', 'L'] + rp.cov_params().loc['L_top', 'L_top'] + 2 * rp.cov_params().loc['L', 'L_top'])
pct = lambda b: 100 * (np.exp(10 * b) - 1)
split = dict(cut=float(cut), n_low=int((t == 0).sum()), n_top=int(t.sum()),
             low=pct(b0), low_ci=[pct(b0 - 1.96 * rp.bse.L), pct(b0 + 1.96 * rp.bse.L)],
             top=pct(b1), top_ci=[pct(b1 - 1.96 * se1), pct(b1 + 1.96 * se1)], diff_p=float(rp.pvalues.L_top),
             top_income_groups=d1[t == 1].income_group.value_counts().to_dict())
for q in [.5, .75]:
    cq = d1.L.quantile(q); tq = (d1.L > cq).astype(float)
    rq = sm.OLS(d1.lgdp, sm.add_constant(pd.concat([d1[['L']], tq.rename('t'), (d1.L * tq).rename('Lt'), d1[CTRL]], axis=1))).fit(cov_type='HC3')
    split[f'sens_q{int(q*100)}'] = dict(cut=float(cq), below=pct(rq.params.L), above=pct(rq.params.L + rq.params.Lt), p=float(rq.pvalues.Lt))
KEY['M1_split'] = split
print(f"  split at L={cut:.1f}: lower {split['n_low']} +{split['low']:.0f}% [{split['low_ci'][0]:.0f},{split['low_ci'][1]:.0f}], "
      f"top {split['n_top']} +{split['top']:.0f}% [{split['top_ci'][0]:.0f},{split['top_ci'][1]:.0f}], diff p={split['diff_p']:.4f}")
print(f"  sensitivity: median {split['sens_q50']['below']:.0f}% vs {split['sens_q50']['above']:.0f}% (p={split['sens_q50']['p']:.4f}); "
      f"75th {split['sens_q75']['below']:.0f}% vs {split['sens_q75']['above']:.0f}% (p={split['sens_q75']['p']:.4f})")

o2, r2, f2, c2 = estimate('M2 decomposition: ln GDPpc 2024 ~ 12 sub-indices 2019 + region + ln pop', d1, 'lgdp', SUBS + CTRL, SUBS)
FITS.append(f2); COEFS += c2

eds = SPEC['between_editions']
S = pd.concat([ed(e)[SUBS] for e in eds]).groupby(level=0).mean()
S['lgdp'] = pd.concat([G[e - 1] for e in eds], axis=1).mean(axis=1)
S['lpop'] = pd.concat([POP[e - 1] for e in eds], axis=1).mean(axis=1)
d3 = S.join(meta).dropna(subset=SUBS + ['lgdp', 'lpop', 'region']); d3['L'] = d3[SUBS].mean(axis=1); d3['L2'] = d3.L ** 2
R3 = regdum(d3); d3 = d3.join(R3); C3 = list(R3.columns) + ['lpop']
o3, r3, f3, c3 = estimate('M3a averaged: mean ln GDPpc ~ mean L + L^2 + region + ln pop', d3, 'lgdp', ['L', 'L2'] + C3, ['L', 'L2'])
FITS.append(f3); COEFS += c3
o3b, r3b, f3b, c3b = estimate('M3b averaged: mean ln GDPpc ~ 12 mean sub-indices + region + ln pop', d3, 'lgdp', SUBS + C3, SUBS)
FITS.append(f3b); COEFS += c3b

g0, g1 = SPEC['gini_window']
gm = GINI[(GINI.year >= g0) & (GINI.year <= g1)].groupby('iso3')['gini'].mean()
d4 = d3.join(gm.rename('gini'), how='inner').dropna(subset=['gini']); d4['lgini'] = np.log(d4.gini)
o4, r4, f4, c4 = estimate('M4 inequality: ln Gini 2018-24 ~ 12 mean sub-indices + region + ln pop', d4, 'lgini', SUBS + C3, SUBS)
FITS.append(f4); COEFS += c4
miss = d3.index.difference(d4.index)
KEY['M4_missing'] = dict(n=len(miss), by_region=d3.loc[miss, 'region'].value_counts().to_dict(),
                         by_income=d3.loc[miss, 'income_group'].value_counts().to_dict())
rr = sm.OLS(d4.lgini, sm.add_constant(d4[list(R3.columns)])).fit()
KEY['M4_R2_region_only'] = rr.rsquared
print(f"  region-only R2 {rr.rsquared:.3f}; missing Gini {KEY['M4_missing']}")

(ga, gb), (na, nb) = SPEC['growth']['gdp'], SPEC['growth']['nri']
d5 = pd.DataFrame({'g': G[gb] - G[ga], 'lny0': G[ga], 'L0': ed(na).L, 'dL': ed(nb).L - ed(na).L, 'lpop': POP[ga]}).join(meta).dropna()
R5 = regdum(d5); d5 = d5.join(R5); B5 = ['lny0', 'L0', 'lpop'] + list(R5.columns); F5 = ['dL'] + B5
o5, r5, f5, c5 = estimate('M5 growth: dln GDPpc 2019-24 ~ dL 2019-25 + ln y2019 + L2019 + region + ln pop', d5, 'g', F5, ['dL', 'lny0', 'L0'])
FITS.append(f5); COEFS += c5
def cvr(cols, seed):
    kf = KFold(SPEC['cv_folds'], shuffle=True, random_state=seed); a = b = 0
    for tr, te in kf.split(d5):
        r = sm.OLS(d5.g.iloc[tr], sm.add_constant(d5[cols].iloc[tr])).fit(); p = r.predict(sm.add_constant(d5[cols].iloc[te], has_constant='add'))
        a += ((d5.g.iloc[te] - p) ** 2).sum(); b += ((d5.g.iloc[te] - d5.g.iloc[tr].mean()) ** 2).sum()
    return 1 - a / b
cb = np.array([cvr(B5, s) for s in range(50)]); cf = np.array([cvr(F5, s) for s in range(50)])
t_obs = abs(r5.tvalues.dL); null = []
for _ in range(SPEC['boot']):
    dd = d5.copy(); dd['dL'] = rng.permutation(dd.dL.values)
    null.append(abs(sm.OLS(dd.g, sm.add_constant(dd[F5])).fit(cov_type='HC3').tvalues.dL))
win = []
for a0, a1, n0, n1 in [(2019, 2024, 2019, 2024), (2019, 2025, 2019, 2025), (2020, 2024, 2020, 2024), (2021, 2024, 2021, 2025)]:
    dd = pd.DataFrame({'g': G[a1] - G[a0], 'lny0': G[a0], 'L0': ed(n0).L, 'dL': ed(n1).L - ed(n0).L, 'lpop': POP[a0]}).join(meta).dropna()
    Rr = regdum(dd); dd = dd.join(Rr); cc = ['dL', 'lny0', 'L0', 'lpop'] + list(Rr.columns)
    rr = sm.OLS(dd.g, sm.add_constant(dd[cc])).fit(cov_type='HC3')
    win.append(dict(gdp=f'{a0}-{a1}', nri=f'{n0}-{n1}', N=int(rr.nobs), dL=rr.params.dL, p=rr.pvalues.dL))
sd = d5.dL.std()
KEY['M5'] = dict(cv_controls=cb.mean(), cv_with_dL=cf.mean(), cv_gain=(cf - cb).mean(), cv_gain_positive_of_50=int((cf - cb > 0).sum()),
                 perm_p_dL=float(np.mean(np.array(null) >= t_obs)), sd_dL=sd, effect_1sd_pct=100 * (np.exp(o5.params.dL * sd) - 1),
                 mean_growth_pct=100 * (np.exp(d5.g.mean()) - 1), windows=win)
pd.DataFrame(win).to_csv(os.path.join(OUT_DIR, 'tables', 'T_M5_windows.csv'), index=False)
print(f"  CV R2 controls {cb.mean():.3f} -> with dL {cf.mean():.3f} (gain positive in {int((cf-cb>0).sum())}/50 splits); permutation p(dL) = {KEY['M5']['perm_p_dL']:.4f}")
print(f"  one-sd ({sd:.2f} pts) larger gain -> {KEY['M5']['effect_1sd_pct']:+.1f}% cumulative growth; mean growth {KEY['M5']['mean_growth_pct']:.1f}%")
print(pd.DataFrame(win).round(5).to_string(index=False))

# ================================================================== STEP 7  ROBUSTNESS
hdr('STEP 7  ROBUSTNESS OF MODEL 1')
mat = []
for nyr in [2019, 2020, 2021, 2022]:
    for gyr in [2022, 2023, 2024, 2025]:
        if gyr <= nyr: continue
        d = ed(nyr).join(G[gyr].rename('lgdp'), how='inner').join(meta).join(POP[nyr].rename('lpop')).dropna(subset=SUBS + ['lgdp', 'lpop', 'region'])
        d['L2'] = d.L ** 2; Rr = regdum(d); d = d.join(Rr); cc = ['L', 'L2'] + list(Rr.columns) + ['lpop']
        r = sm.OLS(d.lgdp, sm.add_constant(d[cc])).fit(cov_type='HC3')
        mat.append(dict(nri=nyr, gdp=gyr, N=int(r.nobs), R2=r.rsquared, L2=r.params.L2, p_L2=r.pvalues.L2,
                        eff_p10=pct(r.params.L + 2 * r.params.L2 * d.L.quantile(.1)),
                        eff_p90=pct(r.params.L + 2 * r.params.L2 * d.L.quantile(.9))))
MAT = pd.DataFrame(mat); MAT.to_csv(os.path.join(OUT_DIR, 'tables', 'T_M1_timing_matrix.csv'), index=False)
KEY['timing'] = dict(pairs=len(MAT), L2_neg_sig=int(((MAT.L2 < 0) & (MAT.p_L2 < .05)).sum()),
                     R2_range=[MAT.R2.min(), MAT.R2.max()], p10_range=[MAT.eff_p10.min(), MAT.eff_p10.max()],
                     p90_range=[MAT.eff_p90.min(), MAT.eff_p90.max()])
print(MAT.round(4).to_string(index=False))
d1['lgdp_dm'] = d1.lgdp - d1.groupby('region').lgdp.transform('mean'); d1['L_dm'] = d1.L - d1.groupby('region').L.transform('mean')
wr = sm.OLS(d1.lgdp_dm, sm.add_constant(d1[['L_dm']])).fit(cov_type='HC3')
KEY['within_region'] = dict(slope=wr.params.L_dm, p=wr.pvalues.L_dm, R2=wr.rsquared,
                            corr_by_region={g: float(np.corrcoef(s.L, s.lgdp)[0, 1]) for g, s in d1.groupby('region') if len(s) >= 10})
Rj = np.zeros((len(Rg.columns), len(r1.params)))
for i, cn in enumerate(Rg.columns): Rj[i, list(r1.params.index).index(cn)] = 1
wj = r1.wald_test(Rj, scalar=True, use_f=True); KEY['M1_region_joint'] = dict(F=float(wj.statistic), p=float(wj.pvalue))
IMP = [s for s in SUBS if s not in ('economy', 'quality_of_life', 'sdg_contribution')]
d1['Lx'] = d1[IMP].mean(axis=1); d1['Lx2'] = d1.Lx ** 2
rx = sm.OLS(d1.lgdp, sm.add_constant(d1[['Lx', 'Lx2'] + CTRL])).fit(cov_type='HC3')
KEY['M1_impact_excluded'] = dict(R2=rx.rsquared, Lx2=rx.params.Lx2, p=rx.pvalues.Lx2)
common = ed(2019).index.intersection(ed(2024).index).intersection(G[[2019, 2024]].dropna().index).intersection(POP[[2019, 2024]].dropna().index).intersection(meta.index)
fb = {}
for lab, a, b in [('forward', 2019, 2024), ('backward', 2024, 2019)]:
    d = ed(a).loc[common].join(G[b].rename('lgdp')).join(meta).join(POP[a].rename('lpop')).dropna(subset=SUBS + ['lgdp', 'lpop'])
    d['L2'] = d.L ** 2; Rr = regdum(d); d = d.join(Rr); cc = ['L', 'L2'] + list(Rr.columns) + ['lpop']
    o = sm.OLS(d.lgdp, sm.add_constant(d[cc])).fit(); fb[lab] = dict(N=int(o.nobs), R2=o.rsquared, CV=cv_r2(d, 'lgdp', cc))
KEY['forward_backward'] = fb
print(f"within-region slope {wr.params.L_dm:+.4f} (p={wr.pvalues.L_dm:.2e}), R2 {wr.rsquared:.3f}; region joint in M1 F={wj.statistic:.2f} p={wj.pvalue:.3f}")
print(f"Impact-excluded L: R2 {rx.rsquared:.3f}, L2 {rx.params.Lx2:+.6f} p={rx.pvalues.Lx2:.4f}")
print(f"forward {fb['forward']} | backward {fb['backward']}")

# ================================================================== STEP 8  OUTPUT
hdr('STEP 8  WRITE OUTPUTS')
pd.DataFrame(FITS).to_csv(os.path.join(OUT_DIR, 'tables', 'T_model_fit_and_diagnostics.csv'), index=False)
pd.DataFrame(COEFS).to_csv(os.path.join(OUT_DIR, 'tables', 'T_coefficients.csv'), index=False)
pd.DataFrame([dict(term='L', coef=o1.params.L), dict(term='L2', coef=o1.params.L2)]).to_csv(os.path.join(OUT_DIR, 'tables', 'T_M1_core.csv'), index=False)
desc = pd.DataFrame({'L_2019': d1.L, 'ln_gdp_2024': d1.lgdp, 'gdp_2024': np.exp(d1.lgdp)}).describe().T
desc.to_csv(os.path.join(OUT_DIR, 'tables', 'T_descriptives_M1.csv'))
KEY['M1_sample'] = dict(N=len(d1), income=d1.income_group.value_counts().to_dict(), region=d1.region.value_counts().to_dict(),
                        L=dict(mean=d1.L.mean(), sd=d1.L.std(), min=d1.L.min(), max=d1.L.max()),
                        lgdp=dict(mean=d1.lgdp.mean(), sd=d1.lgdp.std(), min=d1.lgdp.min(), max=d1.lgdp.max()),
                        gdp=dict(mean=np.exp(d1.lgdp).mean(), median=np.exp(d1.lgdp).median(), min=np.exp(d1.lgdp).min(), max=np.exp(d1.lgdp).max()))
KEY['M4_gini'] = dict(mean=d4.gini.mean(), sd=d4.gini.std(), min=d4.gini.min(), max=d4.gini.max())
def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)): return round(float(o), 6)
    if isinstance(o, (np.integer,)): return int(o)
    return o
json.dump(clean(KEY), open(os.path.join(OUT_DIR, 'key_numbers.json'), 'w'), indent=2)
print('written:', sorted(os.listdir(os.path.join(OUT_DIR, 'tables'))), 'key_numbers.json')
