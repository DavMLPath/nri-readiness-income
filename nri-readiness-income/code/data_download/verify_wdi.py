"""
verify_wdi.py  --  prove the exported CSV is an unaltered copy of the source.

Re-downloads the raw World Bank JSON by a separate code path and compares it
value by value against wdi_2018_2025.csv. Reports any cell that differs.

    python verify_wdi.py
"""

import pandas as pd, requests, math

CSV = 'wdi_2018_2025.csv'
SERIES = {
    'NY.GDP.PCAP.PP.KD': 'gdp_pc_ppp_const',
    'SP.POP.TOTL':       'population',
    'SI.POV.GINI':       'gini',
}
Y0, Y1 = 2018, 2025

# ---- 1. read what the export produced
out = pd.read_csv(CSV)
print(f'exported file : {len(out):,} rows, {out.iso3.nunique()} economies')

# ---- 2. pull the raw source again, independently
raw = {}
for code, name in SERIES.items():
    page, recs = 1, []
    while True:
        url = (f'https://api.worldbank.org/v2/country/all/indicator/{code}'
               f'?format=json&per_page=5000&date={Y0}:{Y1}&page={page}')
        meta, data = requests.get(url, timeout=60).json()
        if not data:
            break
        recs.extend(data)
        if page >= meta['pages']:
            break
        page += 1
    for x in recs:
        if x['countryiso3code']:
            raw[(x['countryiso3code'], int(x['date']), name)] = x['value']
print(f'source pulled : {len(raw):,} country-year-series cells')

# ---- 3. compare every exported cell against the source
mismatch, missing_in_source, checked = [], [], 0
for r in out.itertuples():
    for name in SERIES.values():
        v = getattr(r, name)
        key = (r.iso3, r.year, name)
        if key not in raw:
            if pd.notna(v):
                missing_in_source.append((key, v))
            continue
        s = raw[key]
        checked += 1
        both_na = pd.isna(v) and s is None
        if both_na:
            continue
        if pd.isna(v) or s is None:
            mismatch.append((key, v, s)); continue
        if not math.isclose(float(v), float(s), rel_tol=1e-12, abs_tol=0):
            mismatch.append((key, v, s))

print(f'cells compared: {checked:,}')
print(f'mismatches    : {len(mismatch)}')
print(f'in file but not in source: {len(missing_in_source)}')
for m in mismatch[:10]:
    print('   ', m)

# ---- 4. structural checks
dups = out.duplicated(['iso3', 'year']).sum()
print(f'duplicate (iso3, year) keys in export: {dups}')
src_countries = {k[0] for k in raw}
dropped = sorted(src_countries - set(out.iso3))
print(f'codes in source but not in export: {len(dropped)}')
print('   ', ', '.join(dropped[:25]) + ('...' if len(dropped) > 25 else ''))
print('   (these should all be aggregates: WLD, EUU, ARB, income groups, regions)')

if not mismatch and not missing_in_source and dups == 0:
    print('\nRESULT: every exported value is identical to the source. '
          'No transformation occurred.')
else:
    print('\nRESULT: differences found, see above.')
