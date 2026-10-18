# Hand-check sheet

Five numbers a co-author can re-derive independently, in Excel or any statistics package, without running the pipeline. If all five match, the data construction and the headline model are sound.

---

## 1. Sub-index aggregation rule

**Claim:** each NRI sub-index is the simple mean of its indicator scores.

**Check:** open `nri-2022-dataset.xlsx`, sheet `NRI 2022`, row for Armenia (ARM). The six Access indicators (columns `1.1.1.score` to `1.1.6.score`) are:

| Indicator | Score |
|---|---|
| Mobile tariffs | 55.9760 |
| Handset prices | 38.9358 |
| FTTH/building Internet subscriptions | 29.7501 |
| Population covered by at least a 3G network | 100.0000 |
| International Internet bandwidth | 71.3378 |
| Internet access in schools | 100.0000 |

Their mean is **66.00**, which equals the published Access score in column `1.1.score`.

**Clean version:** dropping the two affordability indicators, the mean of the remaining four is **75.27**. This is the value used in the models.

---

## 2. Recovering the 2019 Content sub-index

**Claim:** the 2019 Content score, not computable from the public file, can be recovered from the published overall score.

**Check for Armenia:**
- Published NRI 2019 score (2019 report, Table 1): **49.84**
- Build the other eleven 2019 sub-indices as means of their indicator codes in `NRI_2019_-_data_for_public_download.xlsx` (e.g. Access = mean of v111–v117). Their sum is **543.39**
- Since the overall score is the mean of twelve sub-indices: Content = 12 × 49.84 − 543.39 = **54.69**

---

## 3. Persistence of the index (within-country share of variance)

**Claim:** within-country variation is 2.59% of total variance of the readiness score.

**Check:** use `tables/T_clean_subindices_2019_2025.csv`, column `L`. Keep economies appearing in at least four editions (129 economies).

1. Total sum of squares: Σ (L − overall mean of L)²
2. Within sum of squares: Σ (L − that country's own mean of L)²
3. Within share = (2) / (1) = **0.0259**

---

## 4. Model 1 explanatory power

**Claim:** readiness raises R² from 0.554 to 0.882.

**Check:** one row per economy (N = 119):
- outcome: ln of `gdp_pc_ppp_const` for 2024 from `wdi_2018_2025.csv`
- readiness: `L` for 2019 from `T_clean_subindices_2019_2025.csv`, and L²
- controls: five region dummies (Africa as reference), ln of 2019 population

Regression A (controls only): **R² = 0.554**
Regression B (controls + L + L²): **R² = 0.882**
Coefficients in B: L = **+0.1003**, L² = **−0.00046**

---

## 5. Model 1 flattening

**Claim:** the slope is steeper among the lower two-thirds of economies.

**Check:** same data as step 4. Split at the 67th percentile of L (L = 58.8). Regress ln GDP on L, a top-third dummy, L × top-third dummy, and the controls.

- Lower two-thirds (79 economies): slope → exp(10 × slope) − 1 = **+88%** per 10 points
- Top third (40 economies): **+34%** per 10 points

---

Any mismatch beyond rounding in the fourth decimal indicates a problem to investigate before submission.
