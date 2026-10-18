"""
pull_controls.py  --  download general-development controls from the World Bank
                      (WDI + Worldwide Governance Indicators) and export one CSV.

Run in Colab or locally (needs internet):
    !pip install -q wbgapi
    !python pull_controls.py

Output: wdi_controls_2015_2025.csv
    iso3, country, year, tertiary_enrol, urban_share, electricity, life_exp,
    investment, industry_share, resource_rents,
    gov_effectiveness, rule_of_law, regulatory_quality, control_corruption

Values are written exactly as returned by the API; no transformation is applied.
"""
import pandas as pd

WDI = {   # World Development Indicators, database 2
    'SE.TER.ENRR':       'tertiary_enrol',      # School enrollment, tertiary (% gross)
    'SP.URB.TOTL.IN.ZS': 'urban_share',         # Urban population (% of total)
    'EG.ELC.ACCS.ZS':    'electricity',         # Access to electricity (% of population)
    'SP.DYN.LE00.IN':    'life_exp',            # Life expectancy at birth, total (years)
    'NE.GDI.TOTL.ZS':    'investment',          # Gross capital formation (% of GDP)
    'NV.IND.TOTL.ZS':    'industry_share',      # Industry incl. construction, value added (% of GDP)
    'NY.GDP.TOTL.RT.ZS': 'resource_rents',      # Total natural resources rents (% of GDP)
}
WGI = {   # Worldwide Governance Indicators, database 3 (estimates, approx. -2.5 to 2.5)
    'GE.EST': 'gov_effectiveness',
    'RL.EST': 'rule_of_law',
    'RQ.EST': 'regulatory_quality',
    'CC.EST': 'control_corruption',
}
YEARS = range(2015, 2026)
TRY_WGI_API = False   # the WGI API route no longer works after the 2025 revision; download the Excel instead
OUT = 'wdi_controls_2015_2025.csv'


def fetch_wbgapi(series, db):
    import wbgapi as wb
    rows = list(wb.data.fetch(list(series), time=YEARS, db=db, skipAggs=True))
    df = pd.DataFrame(rows)[['economy', 'series', 'time', 'value']]
    df['year'] = df['time'].astype(str).str.replace('YR', '', regex=False).astype(int)
    return df.pivot_table(index=['economy', 'year'], columns='series', values='value',
                          aggfunc='first').rename(columns=series)


def fetch_rest(series, source):
    import requests
    frames = []
    for code, name in series.items():
        page, out = 1, []
        while True:
            url = (f'https://api.worldbank.org/v2/country/all/indicator/{code}?source={source}'
                   f'&format=json&per_page=5000&date={min(YEARS)}:{max(YEARS)}&page={page}')
            r = requests.get(url, timeout=60); r.raise_for_status()
            js = r.json()
            if len(js) < 2 or not js[1]:
                break
            out.extend(js[1])
            if page >= js[0]['pages']:
                break
            page += 1
        d = pd.DataFrame([{'economy': x['countryiso3code'], 'year': int(x['date']), name: x['value']}
                          for x in out if x.get('countryiso3code')])
        frames.append(d.set_index(['economy', 'year']))
    return pd.concat(frames, axis=1)


def get(series, db):
    try:
        return fetch_wbgapi(series, db), 'wbgapi'
    except Exception as e:
        print(f'  wbgapi failed for db={db} ({type(e).__name__}); using REST API')
        return fetch_rest(series, db), 'REST'


def main():
    print('downloading WDI controls ...');  a, ra = get(WDI, 2)
    b, rb = None, 'skipped'
    if TRY_WGI_API:
        print('downloading WGI controls ...')
        try:
            b, rb = get(WGI, 3)
            if b is None or b.empty: b, rb = None, 'empty'
        except Exception as e:
            print(f'  WGI download failed ({type(e).__name__}); continuing without governance indicators')
            b, rb = None, 'failed'
    df = (a.join(b, how='outer') if b is not None else a)
    df.index.names = ['economy', 'year']
    df = df.reset_index().rename(columns={'economy': 'iso3'})
    df = df[df.iso3.str.len() == 3]
    try:
        import wbgapi as wb
        names = {e['id']: e['value'] for e in wb.economy.list(skipAggs=True)}
        df = df[df.iso3.isin(names)]           # keep economies, drop regional/income aggregates
        df.insert(1, 'country', df.iso3.map(names))
    except Exception:
        df.insert(1, 'country', '')
    cols = ['iso3', 'country', 'year'] + [c for c in list(WDI.values()) + list(WGI.values()) if c in df.columns]
    df = df[cols].sort_values(['iso3', 'year']).reset_index(drop=True)
    df.to_csv(OUT, index=False)

    print(f'\nroutes: WDI={ra}, WGI={rb}')
    print(f'rows {len(df):,} | economies {df.iso3.nunique()} | years {df.year.min()}-{df.year.max()}')
    print('\nnon-missing values per year (paste this back with the file):')
    print(df.groupby('year')[cols[3:]].count().to_string())
    print(f'\nwritten to {OUT}')
    if b is None:
        print('Governance indicators not included: download the WGI Excel from')
        print('https://datacatalog.worldbank.org/search/dataset/0038026/worldwide-governance-indicators')
        print('and upload it together with this CSV.')


if __name__ == '__main__':
    main()
