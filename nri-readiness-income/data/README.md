# Data

All raw inputs are in `data/raw/`, exactly as received or downloaded (unmodified). The code reads them from there; nothing is downloaded at run time.

`SHA256SUMS.txt` lists a SHA-256 checksum for every raw file. `run_all.py` checks them before running and stops if any file is missing or altered. To check by hand: `cd data/raw && sha256sum -c ../SHA256SUMS.txt` (macOS: `shasum -a 256 -c ../SHA256SUMS.txt`).

| File | Content | Source | Terms |
|---|---|---|---|
| `NRI_2019_-_data_for_public_download.xlsx` | NRI 2019 indicator scores and composite | Portulans Institute (provided to the authors) | Provided privately to the authors. **Keep this repository private until the Portulans Institute agrees to redistribution**; otherwise remove both 2019/2020 files before making it public. |
| `NRI_2020_-_data_for_public_download.xlsx` | NRI 2020 indicator scores, sub-indices and composite | Portulans Institute (provided to the authors) | As above |
| `nri-2021-dataset.xlsx` … `nri-2025-dataset.xlsx` | NRI 2021–2025 datasets (2023 is read for diagnostics only) | Portulans Institute, https://networkreadinessindex.org | Publicly downloadable; check the Portulans Institute's terms of use before redistributing |
| `wdi_2018_2025.csv` | GDP per capita (PPP, constant 2021 $), population, Gini | World Bank, World Development Indicators | CC BY 4.0 |
| `wdi_controls_2015_2025.csv` | Development controls (tertiary enrolment, urban share, electricity access, life expectancy, investment, industry, resource rents) | World Bank, World Development Indicators | CC BY 4.0 |
| `WGI_2026_Governance_Estimates_and_Scores__1996-2025_.xlsx` | Worldwide Governance Indicators | World Bank, Worldwide Governance Indicators | CC BY 4.0 |

World Bank series codes: NY.GDP.PCAP.PP.KD, SP.POP.TOTL, SI.POV.GINI, SE.TER.ENRR, SP.URB.TOTL.IN.ZS, EG.ELC.ACCS.ZS, SP.DYN.LE00.IN, NE.GDI.TOTL.ZS, NV.IND.TOTL.ZS, NY.GDP.TOTL.RT.ZS.

## Re-downloading the World Bank files (optional)

The two WDI files were produced by the scripts in `code/data_download/`. To rebuild them from the World Bank API:

```
cd data/raw
python ../../code/data_download/pull_wdi.py        # -> wdi_2018_2025.csv
python ../../code/data_download/verify_wdi.py      # optional: re-downloads and compares value by value
python ../../code/data_download/pull_controls.py   # -> wdi_controls_2015_2025.csv
```

World Bank data are revised over time, so a fresh download may differ slightly from the files used in the article. The WGI Excel file was downloaded manually from the World Bank WGI website.
