# What Does a Digital Readiness Index Explain? Replication package

Code and data for Margaryan, A., Minasyan, D., Mesropyan, M., Margaryan, S., *What Does a Digital Readiness Index Explain? Outcome Screening, Development Controls and Cross-Country Income* (submitted to the *Journal of Digital Economy*).

Every number, table and test in the article and its supplementary material is produced by the Python scripts in `code/` from the raw files in `data/raw/`.

## Quick start

```
git clone https://github.com/<your-account>/nri-readiness-income.git
cd nri-readiness-income
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py
```

`run_all.py` runs every step in order and saves each step's console output in `outputs/`. A full run takes roughly 10–20 minutes, mostly bootstrap resampling. Use `python run_all.py --skip-verification` to skip the independent re-implementation.

**Data access:** the NRI 2019 and 2020 indicator files in `data/raw/` were provided privately by the Portulans Institute. Keep this repository private until the Portulans Institute agrees to redistribution, or remove those two files before making it public (see `data/README.md`). `run_all.py` first confirms that every raw file matches its checksum in `data/SHA256SUMS.txt`.

## Repository structure

```
run_all.py                     runs everything
requirements.txt               package versions used for the article
data/
  README.md                    sources, series codes and terms of use
  SHA256SUMS.txt               checksums proving the raw files are unmodified
  raw/                         NRI workbooks, World Bank WDI and WGI files
code/
  nri_pipeline.py              data processing, construct screen, sub-indices, panel diagnostics, Models 1-5
  stress_tests.py              specification curves, sample exclusions, growth checks
  test_controls_all.py         development controls; decision rules for H1-H3
  supplementary_checks.py      code reassignment, unscreened Access, Individuals split
  referee_checks.py            exact Oster delta, Box-Cox, region exclusions, wild cluster bootstrap, growth windows
  article_checks.py            R-squared comparison, Oster delta vs maximum R-squared
  data_download/               scripts that downloaded the World Bank files
  verification/                independent re-implementation (own OLS and HC3 code)
outputs/                       results of the last full run (tables/, key_numbers.json, console logs)
docs/
  reproducibility_map.md       which script produces which table
  VERIFICATION.md              verification report
  hand_check.md                numbers that can be re-derived by hand
```

## Where each result comes from

| Article result | Script | Output in `outputs/` |
|---|---|---|
| Construct screen (Table 3); descriptive statistics (Table 4) | `nri_pipeline.py` | `tables/T_screen_all_indicators.csv`, `tables/T_descriptives_M1.csv` |
| Panel diagnostics, Mundlak test (Section 5.1, Appendix A.3) | `nri_pipeline.py` | `key_numbers.json`, `log.txt` |
| Models 1–5; Tables 7 and 9; Table S3.1 | `nri_pipeline.py` | `tables/T_coefficients.csv`, `tables/T_model_fit_and_diagnostics.csv` |
| Table 5; Table 10; H2 with all controls | `test_controls_all.py` | `controls_output.txt`, `tables/T_controls_*.csv` |
| Table 6; Oster δ vs maximum R² | `article_checks.py` | `article_checks_output.txt` |
| Table 8 | `supplementary_checks.py` | `supplementary_checks_output.txt` |
| Table S4.1; specification curves; sample exclusions; growth checks | `stress_tests.py` | `stress_tests_output.txt` |
| Exact Oster δ; Box–Cox; region exclusions; wild cluster bootstrap | `referee_checks.py` | `referee_checks_output.txt` |
| Independent replication; Table S3.2 | `verification/indep*.py` | `verification/independent_check_output.txt` |
| Independent recomputation of Table 3 | `verification/section4/*.py` | `verification/section4_output.txt` |

## Specification

The model specification, the list of screened indicators and the decision rules are fixed in the `SPEC` block at the top of `code/nri_pipeline.py` and in the header of `code/test_controls_all.py`. Checks added after the main results are labelled "post hoc" in the scripts and in the article.

## Known data limitations

- The 2023 NRI edition records missing values as zeros and is excluded from analyses that rebuild sub-indices.
- Published Quality of Life sub-indices for 2024–2025 cannot be reproduced from their indicators; a rebuilt version is used.
- One 2019 Content indicator is confidential; the 2019 Content sub-index is recovered from the published composite (Appendix A.1).

## Licence and citation

Code: MIT licence (see `LICENSE`). Data: see `data/README.md`. Please cite the article when using this package.
