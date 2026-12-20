"""Check the panel against the design figures and write Tables S3, S4 and S5 and the stack attrition table.

Inputs are data/ita_rows_2016_2025.parquet, data/site_links.parquet, data/stacks.parquet and
output/logs/parse_ita_by_year.csv. Outputs go to output/tables/ and output/logs/panel_checks.txt.
"""
import pathlib
import importlib.util
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA, TAB, LOG = ROOT / 'data', ROOT / 'output' / 'tables', ROOT / 'output' / 'logs'
spec = importlib.util.spec_from_file_location('b', ROOT / 'code' / '06_build_stacks.py')
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)
OUT = []


def say(*a):
    line = ' '.join(str(x) for x in a)
    print(line)
    OUT.append(line)


def group(s):
    return np.where(pd.Series(s).isin(b.TREATED), s,
                    np.where(pd.Series(s).isin(b.LATER), 'later_acting',
                             np.where(pd.Series(s).isin(b.COMPARISON), 'comparison', 'other')))


def main():
    d = pd.read_parquet(DATA / 'ita_rows_2016_2025.parquet',
                        columns=['row_key', 'file_year', 'state', 'naics6', 'amazon', 'annual_average_employees',
                                 'total_hours_worked', 'hours_per_employee', 'total_deaths', 'total_dafw_cases',
                                 'total_djtr_cases', 'total_other_cases', 'clean', 'core_industry'])
    d = d.merge(pd.read_parquet(DATA / 'site_links.parquet'), on='row_key')
    d = d[d['state'].isin(b.STATES50)].copy()
    d['grp'] = group(d['state'])
    n = d['naics6']
    wa_list = b.LAWS['WA']['cover'](n)
    emp = d['annual_average_employees']

    # Design check 1. Rows dropped by the cleaning rule under the Washington list.
    say('Rows in the Washington list failing the cleaning rule (design 1,019, 998, 976 and 1,366)')
    for y in [2016, 2018, 2021, 2025]:
        m = wa_list & (d['file_year'] == y)
        say(f'  {y}: {int((m & ~d["clean"]).sum())} of {int(m.sum())} rows; usable {int((m & d["clean"]).sum())}')
    say('  CA usable sites with 100 or more employees, 2016 and 2018 (design 193 and 605):',
        [int((wa_list & d['clean'] & (d['state'] == 'CA') & (emp >= 100) & (d['file_year'] == y)).sum())
         for y in [2016, 2018]])

    # Design check 2. Table C under the design coding (Oregon coded as Washington) and under the final coding.
    design_cover = dict(b.LAWS)
    design_cover = {k: v['cover'] for k, v in design_cover.items()}
    design_cover['OR'] = b.LAWS['WA']['cover']
    thr = {k: v['thr'] for k, v in b.LAWS.items()}
    rows = []
    for coding, cover in [('design', design_cover), ('final', {k: v['cover'] for k, v in b.LAWS.items()})]:
        for y in [2018, 2021, 2025]:
            x = d[(d['file_year'] == y) & d['clean']]
            rec = {'coding': coding, 'year': y}
            for s in b.TREATED:
                m = (x['state'] == s) & cover[s](x['naics6']) & (x['annual_average_employees'] >= thr[s])
                rec[s] = f'{int(m.sum())} ({int(x.loc[m, "amazon"].sum())})'
            m = x['state'].isin(b.COMPARISON) & b.LAWS['WA']['cover'](x['naics6']) & (x['annual_average_employees'] >= 100)
            rec['comparison'] = f'{int(m.sum())} ({int(x.loc[m, "amazon"].sum())})'
            rows.append(rec)
    tc = pd.DataFrame(rows)
    tc.to_csv(TAB / 'check_table_c.csv', index=False)
    say('\nTable C reproduction. Design 2018: CA 583 (37), MN 32 (2), NY 228 (2), OR 70 (3), WA 88 (7), '
        'comparison 3,983 (164). 2021: 575 (33), 35 (5), 254 (20), 68 (3), 117 (9), 4,355 (209). '
        '2025: 724 (67), 49 (10), 371 (38), 69 (6), 151 (16), 5,508 (333).')
    say(tc.to_string(index=False))

    # Table S3. Files, rows and cleaning steps by year.
    log = pd.read_csv(LOG / 'parse_ita_by_year.csv')
    core = d[d['core_industry']]
    s3 = []
    for y, g in core.groupby('file_year'):
        hpe = g['hours_per_employee']
        cnt = g[['total_deaths', 'total_dafw_cases', 'total_djtr_cases', 'total_other_cases']]
        s3.append({'year': y, 'core_rows_50_states_dc': len(g),
                   'employees_not_positive': int((~(g['annual_average_employees'] > 0)).sum()),
                   'hours_not_positive': int((~(g['total_hours_worked'] > 0)).sum()),
                   'hours_per_employee_below_500': int((hpe < 500).sum()),
                   'hours_per_employee_above_4000': int((hpe > 4000).sum()),
                   'case_counts_missing_or_negative': int((cnt.isna() | (cnt < 0)).any(axis=1).sum()),
                   'rows_failing_any_rule': int((~g['clean']).sum()), 'clean_rows': int(g['clean'].sum())})
    s3 = log.merge(pd.DataFrame(s3), on='year')
    s3.to_csv(TAB / 'table_s3_cleaning_by_year.csv', index=False)
    say('\nTable S3 written:', len(s3), 'years')

    # Table S4. Share of clean rows in the covered-industry lists with 20 or more employees in year t whose site
    # has a row in year t + 1, by state group and cumulative linking method.
    any_list = np.zeros(len(d), dtype=bool)
    for s in b.TREATED:
        any_list |= b.LAWS[s]['cover'](n).values
    any_list |= (n == '492110').values
    base = d[any_list & d['clean'] & (emp >= 20)]
    s4 = []
    for col, label in [('site_s1', 'identifier'), ('site_s2', 'plus EIN and ZIP'),
                       ('site_s3', 'plus address and ZIP'), ('site_id', 'plus fuzzy match')]:
        nxt = set(zip(d[col], d['file_year'] - 1))
        hit = pd.Series([(s, y) in nxt for s, y in zip(base[col], base['file_year'])], index=base.index)
        t = base.assign(hit=hit).groupby(['grp', 'file_year'])['hit'].agg(['size', 'mean']).reset_index()
        t['method'] = label
        s4.append(t)
    s4 = pd.concat(s4)
    s4 = s4[s4['file_year'] < 2025].rename(columns={'file_year': 'year_t', 'size': 'rows_t', 'mean': 'share_linked_t1'})
    s4.to_csv(TAB / 'table_s4_link_rates.csv', index=False)
    wide = s4.pivot_table(index=['grp', 'method'], columns='year_t', values='share_linked_t1').round(3)
    say('\nTable S4, share linked to t + 1 (rows in any quota-law list or couriers, 20+ employees, clean)')
    say(wide.to_string())

    # Table S5. Sites by state group, NAICS group, size band and year, with Amazon.
    x = d[d['clean'] & any_list]
    ng = np.select([x['naics6'].eq('493110'), x['naics6'].str.startswith('493'), x['naics6'].str.startswith('423'),
                    x['naics6'].str.startswith('424'), x['naics6'].eq('454110'), x['naics6'].eq('492110')],
                   ['493110', 'other 493', '423', '424', '454110', '492110'], 'other')
    band = pd.cut(x['annual_average_employees'], [0, 19, 99, 249, 999, np.inf],
                  labels=['1 to 19', '20 to 99', '100 to 249', '250 to 999', '1,000 or more'])
    s5 = x.assign(naics_group=ng, size_band=band).groupby(['grp', 'naics_group', 'size_band', 'file_year'],
                                                           observed=True).agg(sites=('site_id', 'size'),
                                                                              amazon_sites=('amazon', 'sum'))
    s5.reset_index().to_csv(TAB / 'table_s5_sites_by_state_naics_size_year.csv', index=False)
    say('\nTable S5 written:', len(s5), 'rows')

    # Stack attrition and the balanced panel, for the covered-site sample.
    st = pd.read_parquet(DATA / 'stacks.parquet', columns=['stack', 'role', 'site_id', 'year', 'clean', 'amazon_ref',
                                                          'covered_site', 'law_year'])
    st = st[st['covered_site'] & st['role'].isin(['treated', 'comparison'])]
    ref = st[st['year'] == st['law_year'] - 1].groupby(['stack', 'role'])['site_id'].nunique()
    yr = st[st['clean']].groupby(['stack', 'role', 'year'])['site_id'].nunique().unstack()
    share = yr.div(ref, axis=0).round(3)
    w = st[st['clean'] & st['year'].between(2018, 2025)].groupby(['stack', 'role', 'site_id'])['year'].nunique()
    bal = (w == 8).groupby(['stack', 'role']).sum()
    amz = st[st['year'] == st['law_year'] - 1].groupby(['stack', 'role'])['amazon_ref'].sum()
    att = pd.concat({'reference_year_sites': ref, 'amazon_sites': amz, 'balanced_2018_2025': bal}, axis=1)
    att = att.join(yr.add_prefix('clean_rows_')).join(share.add_prefix('share_of_ref_'))
    att.reset_index().to_csv(TAB / 'stack_attrition.csv', index=False)
    say('\nCovered-site stacks: sites with a clean row by year, as a share of reference-year sites')
    say(att[['reference_year_sites', 'amazon_sites', 'balanced_2018_2025']].to_string())
    say(share.to_string())
    (LOG / 'panel_checks.txt').write_text('\n'.join(OUT) + '\n')


if __name__ == '__main__':
    main()
