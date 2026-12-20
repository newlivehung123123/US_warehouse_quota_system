"""Build the estimation file from the five stacks.

Keeps rows that pass the cleaning rule, in treated, comparison and later-acting states, for 2016 to 2025.
Applies the 180-day rule to day totals and merges the trigger ratios (primary ratio: TRC rate of
the site over the trigger built from the national SOII average of the previous year).

Day rule (29 CFR 1904.7(b)(3)): an employer may stop counting days for one case at 180 days away and
restricted in total. Days away come only from DAFW cases, and days of transfer can come from DAFW or DJTR
cases, so days away are capped at 180 times the DAFW cases and the total at 180 times the DART cases.
Writes data/analysis.parquet and output/tables/day_cap_counts.csv.
"""
import pathlib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
TAB = ROOT / 'output' / 'tables'

KEEP = ['row_key', 'stack', 'site_id', 'year', 'state', 'state_ref', 'naics6', 'naics_ref', 'company_name',
        'amazon', 'amazon_ref', 'employees', 'employees_ref', 'employer_emp_state', 'hours', 'role',
        'in_list', 'covered_site', 'covered_statewide', 'small_uncovered', 'courier', 'placebo_naics',
        'law_year', 'event_time', 'partial_year', 'post_full', 'treated', 'industry_group', 'core_industry',
        'total_deaths', 'total_dafw_cases', 'total_djtr_cases', 'total_other_cases', 'total_dafw_days',
        'total_djtr_days', 'total_injuries', 'dart_cases', 'trc_cases', 'days']


def main():
    s = pd.read_parquet(DATA / 'stacks.parquet')
    s = s[s['clean'] & s['role'].isin(['treated', 'comparison', 'later_acting'])][KEEP].copy()

    cap_away = 180 * s['total_dafw_cases']
    cap_all = 180 * s['dart_cases']
    s['dafw_days_cap'] = np.minimum(s['total_dafw_days'], cap_away)
    s['djtr_days_cap'] = np.minimum(s['total_djtr_days'], (cap_all - s['dafw_days_cap']).clip(lower=0))
    s['days_cap'] = s['dafw_days_cap'] + s['djtr_days_cap']
    s['over_cap_total'] = s['days'] > cap_all
    s['over_cap_any'] = s['over_cap_total'] | (s['total_dafw_days'] > cap_away)
    s['other_cases'] = s['total_other_cases'] + s['total_deaths']
    s['djtr_other_cases'] = s['total_djtr_cases'] + s['other_cases']

    t = pd.read_parquet(DATA / 'trigger_ratios.parquet').drop(columns=['site_id', 'year'])
    s = s.merge(t, on=['row_key', 'stack'], how='left', validate='one_to_one')
    s['trigger_ratio'] = np.where(s['stack'].eq('MN'), s['ratio_mn_rule_us_trc_prev'],
                                  s['ratio_ca_rule_us_trc_prev'])
    s.to_parquet(DATA / 'analysis.parquet', index=False)

    rows = []
    p = s.drop_duplicates('row_key')
    for name, q in [('all rows, 2018 to 2025', p[p['year'].between(2018, 2025)]),
                    ('core industry, 100 or more employees, 2018 to 2025',
                     p[p['year'].between(2018, 2025) & p['core_industry'] & (p['employees'] >= 100)])]:
        rows.append({'sample': name, 'site_years': len(q), 'over_cap_total': int(q['over_cap_total'].sum()),
                     'over_cap_any': int(q['over_cap_any'].sum()),
                     'days_reported': float(q['days'].sum()), 'days_after_cap': float(q['days_cap'].sum())})
    pd.DataFrame(rows).to_csv(TAB / 'day_cap_counts.csv', index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print('rows', len(s), s.groupby(['stack', 'role']).size().unstack().to_string())


if __name__ == '__main__':
    main()
