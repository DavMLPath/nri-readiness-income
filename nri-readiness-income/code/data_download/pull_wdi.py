"""
pull_wdi.py  --  download the World Bank series needed for the NRI models
                 and export one tidy CSV.

Run locally (needs internet):

    pip install wbgapi pandas
    python pull_wdi.py

Output: wdi_2018_2025.csv  with columns
    iso3, country, year, gdp_pc_ppp_const, population, gini

Works with wbgapi if installed; otherwise falls back to the plain REST API
(no key required, requests only).
"""

import sys
import pandas as pd

SERIES = {
    'NY.GDP.PCAP.PP.KD': 'gdp_pc_ppp_const',   # GDP per capita, PPP, constant 2021 int'l $
    'SP.POP.TOTL':       'population',          # total population
    'SI.POV.GINI':       'gini',                # Gini index (irregular coverage)
}
YEARS = range(2018, 2026)
OUT = 'wdi_2018_2025.csv'


# ----------------------------------------------------------------- route A
def fetch_wbgapi():
    import wbgapi as wb
    rows = list(wb.data.fetch(list(SERIES), time=YEARS, skipAggs=True))
    df = pd.DataFrame(rows)[['economy', 'series', 'time', 'value']]
    df['year'] = df['time'].str.replace('YR', '', regex=False).astype(int)
    df = df.pivot_table(index=['economy', 'year'], columns='series',
                        values='value', aggfunc='first').reset_index()
    df = df.rename(columns={'economy': 'iso3', **SERIES})
    names = {e['id']: e['value'] for e in wb.economy.list(skipAggs=True)}
    df.insert(1, 'country', df['iso3'].map(names))
    return df


# ----------------------------------------------------------------- route B
def fetch_rest():
    import requests
    frames = []
    for code, name in SERIES.items():
        page, out = 1, []
        while True:
            url = (f'https://api.worldbank.org/v2/country/all/indicator/{code}'
                   f'?format=json&per_page=5000&date={min(YEARS)}:{max(YEARS)}&page={page}')
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            meta, data = r.json()
            if not data:
                break
            out.extend(data)
            if page >= meta['pages']:
                break
            page += 1
        d = pd.DataFrame([{
            'iso3': x['countryiso3code'],
            'country': x['country']['value'],
            'year': int(x['date']),
            name: x['value'],
        } for x in out if x['countryiso3code']])
        frames.append(d.set_index(['iso3', 'country', 'year']))
    df = pd.concat(frames, axis=1).reset_index()
    # the REST endpoint returns aggregates (EUU, WLD, ...) alongside economies;
    # aggregates have no ISO3 in the country list, so drop rows whose code is
    # not three letters or is a known regional/income grouping
    aggs = {'AFE','AFW','ARB','CSS','CEB','EAR','EAS','EAP','TEA','EMU','ECS','ECA','TEC',
            'EUU','FCS','HPC','HIC','IBD','IBT','IDB','IDX','IDA','LTE','LCN','LAC','TLA',
            'LDC','LMY','LIC','LMC','MEA','MNA','TMN','MIC','NAC','INX','OED','OSS','PSS',
            'PST','PRE','SST','SAS','TSA','SSF','SSA','TSS','UMC','WLD'}
    df = df[df['iso3'].str.len().eq(3) & ~df['iso3'].isin(aggs)]
    return df


# ------------------------------------------------------------------- main
def main():
    try:
        df = fetch_wbgapi()
        route = 'wbgapi'
    except ImportError:
        df = fetch_rest()
        route = 'REST API'

    for c in ['gdp_pc_ppp_const', 'population', 'gini']:
        if c not in df.columns:
            df[c] = pd.NA
    df = df[['iso3', 'country', 'year', 'gdp_pc_ppp_const', 'population', 'gini']]
    df = df.sort_values(['iso3', 'year']).reset_index(drop=True)
    df.to_csv(OUT, index=False)

    # ---- sanity report, paste this back with the file
    print(f'route            : {route}')
    print(f'rows             : {len(df):,}')
    print(f'economies        : {df.iso3.nunique()}')
    print(f'years            : {df.year.min()}-{df.year.max()}')
    print('\nnon-missing values per year:')
    print(df.groupby('year')[['gdp_pc_ppp_const', 'population', 'gini']]
            .count().to_string())
    print('\nspot checks (GDP pc, PPP, constant 2021 int$):')
    for iso in ['USA', 'DEU', 'ARM', 'CHN']:
        s = df[(df.iso3 == iso) & df.gdp_pc_ppp_const.notna()]
        if len(s):
            print(f'  {iso}', {int(r.year): round(r.gdp_pc_ppp_const)
                               for r in s.itertuples()})
    print(f'\nwritten to {OUT}')


if __name__ == '__main__':
    main()
