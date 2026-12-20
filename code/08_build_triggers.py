"""Injury-trigger benchmarks from BLS SOII and the ratio of every site rate to the trigger (H3a).

California rule, Labor Code 2107(b): a site rate of at least 1.5 times the average annual injury rate of
the warehousing industry. The benchmark is the SOII rate for NAICS 493, private industry, all US (primary)
and California (variant).
Minnesota rule, Statutes 182.6526: a site rate at least 30% above the average rate for the industry of the
site. The benchmark is the SOII rate for the most detailed NAICS level that BLS publishes for the
reference-year code of the site (six digits, then five, four and three), all US (primary) and Minnesota
(variant).
The primary trigger rate is TRC and the alternative is DART. The primary benchmark year is the year before
the ITA year, because BLS publishes the average for a year in November of the following year. The
current-year benchmark is a variant (Table S21).
Writes data/trigger_benchmarks.csv, data/trigger_ratios.parquet and output/tables/trigger_benchmarks_wide.csv.
"""
import pathlib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
TAB = ROOT / 'output' / 'tables'

AREA = {'US': '100', 'CA': '106', 'MN': '127'}
CASE = {'trc': '1', 'dart': '2'}
MULT = {'ca_rule': 1.5, 'mn_rule': 1.3}

s = pd.read_csv(ROOT / 'data_raw/bls_soii/soii_rates_2016on.tsv', sep='\t', dtype=str)
s['value'] = pd.to_numeric(s['value'], errors='coerce')
s = s[(s.data_type == '3') & s.case_type.isin(CASE.values()) & s.area.isin(AREA.values()) & s.value.notna()]
s['year'] = s['year'].astype(int)
soii = s.set_index(['area', 'industry', 'case_type', 'year'])['value']
assert soii.index.is_unique


def lookup(naics6, area, case, year):
    """SOII rate at the most detailed published level for a six-digit code. Returns (rate, level)."""
    for lvl, code in ((6, naics6), (5, naics6[:5] + '0'), (4, naics6[:4] + '00'), (3, naics6[:3] + '000')):
        v = soii.get((area, code, case, year))
        if v is not None and not np.isnan(v):
            return v, lvl
    return np.nan, 0


st = pd.read_parquet(DATA / 'stacks.parquet',
                     columns=['row_key', 'stack', 'site_id', 'year', 'state', 'naics_ref', 'employees',
                              'trc_rate', 'dart_rate', 'clean', 'role', 'covered_site'])
assert not st.duplicated(['stack', 'site_id', 'year']).any()
years = sorted(st['year'].unique())
codes = sorted(st['naics_ref'].dropna().unique())

# Benchmark table, one row per rule, geography, industry code, measure and benchmark year
rows = []
for y in range(2015, 2026):
    for m, c in CASE.items():
        for geo in ('US', 'CA'):
            v = soii.get((AREA[geo], '493000', c, y), np.nan)
            rows.append(dict(rule='ca_rule', geo=geo, naics6='all', measure=m, year=y, rate=v, level=3))
        for geo in ('US', 'MN'):
            for n in codes:
                v, lvl = lookup(n, AREA[geo], c, y)
                rows.append(dict(rule='mn_rule', geo=geo, naics6=n, measure=m, year=y, rate=v, level=lvl))
bench = pd.DataFrame(rows)
bench.to_csv(DATA / 'trigger_benchmarks.csv', index=False)

# Ratio of the site rate to the trigger for every stack row
out = st[['row_key', 'stack', 'site_id', 'year']].copy()
for rule, geos in (('ca_rule', ('US', 'CA')), ('mn_rule', ('US', 'MN'))):
    for geo in geos:
        b = bench[(bench.rule == rule) & (bench.geo == geo)]
        for m in CASE:
            bm = b[b.measure == m]
            for timing, lag in (('prev', 1), ('curr', 0)):
                if rule == 'ca_rule':
                    key = bm.set_index('year')['rate']
                    benchmark = (st['year'] - lag).map(key)
                else:
                    key = bm.set_index(['naics6', 'year'])['rate']
                    idx = pd.MultiIndex.from_arrays([st['naics_ref'], st['year'] - lag])
                    benchmark = pd.Series(key.reindex(idx).values, index=st.index)
                name = f'ratio_{rule}_{geo.lower()}_{m}_{timing}'
                out[name] = st[f'{m}_rate'] / (MULT[rule] * benchmark)
                if rule == 'mn_rule' and geo == 'US' and m == 'trc' and timing == 'prev':
                    lv = bm.set_index(['naics6', 'year'])['level']
                    out['mn_rule_us_level_prev'] = lv.reindex(idx).values
out.to_parquet(DATA / 'trigger_ratios.parquet', index=False)

# Wide table of the benchmarks that apply to every site (California rule) for Table S21 and the build note
w = bench[bench.rule == 'ca_rule'].pivot_table(index=['geo', 'measure'], columns='year', values='rate')
w.to_csv(TAB / 'trigger_benchmarks_wide.csv')

# Checks
print(w.round(1).to_string())
prim = 'ratio_ca_rule_us_trc_prev'
chk = st.join(out[[prim, 'ratio_mn_rule_us_trc_prev', 'mn_rule_us_level_prev']])
sub = chk[chk.clean & (chk.employees >= 100) & chk.year.between(2018, 2025)]
print('\nrows with 100+ employees and a clean row, 2018 to 2025:', len(sub))
print('missing primary California ratio:', int(sub[prim].isna().sum()))
print('missing primary Minnesota ratio:', int(sub['ratio_mn_rule_us_trc_prev'].isna().sum()))
print('Minnesota rule benchmark level (share of rows):')
print(sub['mn_rule_us_level_prev'].value_counts(normalize=True).sort_index().round(4).to_string())
cov = sub[(sub.role == 'treated') & sub.covered_site & sub['stack'].isin(['CA', 'MN'])]
cov = cov.assign(ratio=np.where(cov['stack'] == 'CA', cov[prim], cov['ratio_mn_rule_us_trc_prev']))
print('\nshare of covered treated rows at or above the trigger, by stack and year')
print(cov.groupby(['stack', 'year']).ratio.agg(n='size', at_or_above=lambda r: (r >= 1).mean()).round(3).to_string())
