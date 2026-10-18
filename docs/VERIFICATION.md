# Verification report (6 October 2026)

## 1. Fresh end-to-end re-run
All four scripts (`nri_pipeline.py`, `stress_tests.py`, `test_controls_all.py`, `supplementary_checks.py`) were copied to an empty folder and run from the raw files in a newly built Python environment.

| Output | Result |
|---|---|
| `key_numbers.json` (166 values) | 0 differences |
| 9 pipeline tables + 3 control tables | identical; max numeric difference 1e-11 (floating point) |
| `stress_tests_output.txt`, `controls_output.txt` | identical |
| `supplementary_checks_output.txt` | identical apart from a header line |

## 2. Independent re-implementation (`indep.py`, `indep2.py`, `indep3.py`)
These scripts are written separately from the pipeline. They use their own OLS and HC3 code, rebuild the 2019 sub-indices directly from the raw workbook, take regions from the 2020 workbook rather than the pipeline's metadata, and rebuild the controls from the raw CSV and WGI Excel files.

| Number | Pipeline | Independent |
|---|---|---|
| 2019 screened composite | — | max difference 7e-15 for all 121 economies |
| Model 1: N, R² controls → with readiness | 119, 0.554 → 0.882 | 119, 0.554 → 0.882 |
| Linear readiness coefficient, R² | 0.0488, 0.871 | 0.0488, 0.871 |
| Vertex of quadratic | 109.1 | 109.1 |
| Group split: cut, lower, top | 58.79, 88%, 34% | 58.79, 88%, 34% |
| All controls: β, retained, per 10 points | 0.0271, 55%, 31% | 0.0271, 55%, 31% |
| Oster δ (all controls) | 1.64 | 1.64 |
| Model 2: Individuals, Trust | 0.0220, 0.0142 | 0.0220, 0.0142 |
| Access screened / unscreened | 0.0026 / 0.0144 | 0.0026 / 0.0144 |
| Affordability R² | 0.856 | 0.856 |
| Digital / education components | 0.0202 / 0.0042 | 0.0202 / 0.0042 |
| Within-country variance share | 2.6% | 2.6% |
| Growth dL | 0.00594 | 0.00594 |

Differences in p-values (for example 0.0063 vs 0.0075 for β with all controls) arise because statsmodels uses normal critical values with HC3, while the independent code uses t critical values. Both are below 0.01.

## 3. Assumptions
- **Normality:** Jarque–Bera p = 0.31 (Model 1) and 0.62 (Model 2). Not rejected.
- **Functional form:** RESET p = 0.46. Adequate.
- **Heteroscedasticity:** present (Breusch–Pagan p < 0.001). Residual SD is 0.47 in the lowest readiness third, 0.31 in the middle third and 0.24 in the top third. The quadratic term remains significant under every treatment: classical p = 0.0015, HC0 0.0025, HC1 0.0036, HC3 0.005–0.006, wild bootstrap 0.007, FGLS 0.0004.
- **Collinearity:** VIF is 2.3 with centred readiness terms. The maximum VIF among sub-indices in Model 2 is 10.6, so individual sub-index coefficients are judged only by the robustness criteria.

## 4. Oster δ (corrected after the internal review)

The values 1.64 and 2.95 reported earlier come from Oster's approximation, which is unreliable here because the controls explain 95.6% of the variance of readiness. The exact solution (`referee_checks.py`, checked by simulation) gives δ = 0.26 with all development controls and δ = 1.08 with region and population only (N = 110), or 0.99 on N = 119. The article uses the exact values.

## 4b. Earlier caveat (superseded)
The Oster δ of 1.64 is measured against the uncontrolled regression, which is standard. Measured from the region-and-population model, the development controls give δ = 0.94. Unobserved factors about as important as the development controls themselves could therefore remove what remains of the association. The bias-adjusted β at δ = 1 is still positive (0.0106).

## 5. Wording fix
`test_controls_all.py` output headers now say "decision rules specified before estimation" instead of "pre-registered".
