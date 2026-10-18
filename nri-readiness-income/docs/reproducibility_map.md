# Reproducibility map

Scripts and output files behind each result in the article (main-text table numbers; S-prefixed items are in the supplementary file).

| Result | Script | Output |
|:--|:--|:--|
| Construct screen (Table 3); descriptives (Table 4) | nri_pipeline.py | tables/T_screen_all_indicators.csv; tables/T_descriptives_M1.csv |
| Independent recomputation of Table 3 correlations | verification/section4/s4.py, screen.py | verification/section4/screen_recomputed.csv |
| Panel diagnostics, Mundlak test (Section 5.1, Appendix A.3) | nri_pipeline.py | key_numbers.json; log.txt |
| Models 1--5; Tables 7 and 9; Table S3.1 | nri_pipeline.py | tables/T_coefficients.csv; tables/T_model_fit_and_diagnostics.csv |
| Table 5; Table 10; H2 with all controls | test_controls_all.py | controls_output.txt; tables/T_controls_H1--H3.csv |
| Table 6; Oster δ sensitivity to the maximum R² | article_checks.py | article_checks_output.txt |
| Table 8 | supplementary_checks.py | supplementary_checks_output.txt |
| Table S4.1; specification curves; sample exclusions; growth checks | stress_tests.py | stress_tests_output.txt |
| Exact Oster δ; Box--Cox; region exclusions; wild cluster bootstrap; growth windows | referee_checks.py | referee_checks_output.txt |
| Independent replication; Table S3.2 | verification/indep.py, indep2.py, indep3.py | verification/independent_check_output.txt |
