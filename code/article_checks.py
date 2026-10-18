"""Article checks added at the final revision (POST HOC, NOT SPECIFIED IN ADVANCE).
Table 6 (R-squared comparison, N = 110) and the sensitivity of the exact Oster delta
to the assumed maximum R-squared (Section 6.1, Appendix A.7).
Run from the replication folder after test_controls_all.py inputs are in place."""
import io, contextlib, pandas as pd, numpy as np
import statsmodels.api as sm
from scipy.optimize import brentq
src = open('test_controls_all.py').read().split("hdr('A. H1")[0].replace("hdr('0. OVERLAP", "(lambda *a:None)('0")
with contextlib.redirect_stdout(io.StringIO()):
    exec(src)

def oster_delta(y, x, W, rmax, bstar=0.0):
    """Exact Oster (2019) delta for beta* (cubic solution); also returns the approximation."""
    so = sm.OLS(y, sm.add_constant(x)).fit()
    lo = sm.OLS(y, sm.add_constant(pd.concat([x, W], axis=1))).fit()
    bo, ro, bt, rt = so.params.iloc[1], so.rsquared, lo.params.iloc[1], lo.rsquared
    sy, sx = y.var(), x.var()
    tx = sm.OLS(x, sm.add_constant(W)).fit().resid.var()
    b = bt - bstar
    num = b*(rt-ro)*sy*tx + b*sx*tx*(bo-bt)**2 + 2*b**2*(tx*(bo-bt)*sx) + b**3*(tx*sx-tx**2)
    den = (rmax-rt)*sy*(bo-bt)*sx + b*(rmax-rt)*sy*(sx-tx) + b**2*(tx*(bo-bt)*sx) + b**3*(tx*sx-tx**2)
    return num/den, bt*(rt-ro)/((bo-bt)*(rmax-rt))

f = full
R = lambda cols: sm.OLS(f.lgdp, sm.add_constant(f[cols])).fit().rsquared
print('TABLE 6. R-squared, N =', len(f))
for lab, cols in [('Readiness alone', ['L']), ('Eight development controls alone', ALLC),
                  ('Region and population', BASE), ('Region, population, readiness', ['L']+BASE),
                  ('Region, population, development controls', BASE+ALLC), ('All', ['L']+BASE+ALLC)]:
    print(f'  {lab:45s} {R(cols):.3f}')
print('Share of variance of L explained by region, population and controls:',
      round(sm.OLS(f.L, sm.add_constant(f[BASE+ALLC])).fit().rsquared, 3))
print('\nOSTER DELTA (exact; approximation in brackets), N =', len(f))
for lab, W in [('region+pop', f[BASE]), ('region+pop+all controls', f[BASE+ALLC])]:
    for rmax in [1.0, 0.97, 0.95, 0.94]:
        d, a = oster_delta(f.lgdp, f.L, W, rmax)
        print(f'  {lab:25s} Rmax={rmax:.2f}: delta={d:.2f} [{a:.2f}]')
r1 = brentq(lambda r: oster_delta(f.lgdp, f.L, f[BASE+ALLC], r)[0] - 1, 0.932, 1.0)
print(f'  All controls: delta = 1 at Rmax = {r1:.3f}')
