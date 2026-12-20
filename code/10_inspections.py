"""Count OSHA inspections in the quota-law industries by state and year, with the warehousing national emphasis code.

Input is data_raw/osha_enforcement (inspections opened from 2016 in NAICS 423, 424, 4541, 492 and 493, and
their emphasis codes). An inspection counts under the national emphasis programme on warehousing (CPL
03-00-026, in effect from 13 July 2023) when any of its emphasis rows carries the value WAREHOUSE23. An
inspection carries a local or state warehouse emphasis code when a row names warehousing with any other value.
An inspection is by a State Plan office when the third digit of the reporting identifier is 5.
Rates divide inspections by the number of sites in the same state, year and industry group that filed a
clean Form 300A with 100 or more employees.
Writes output/tables/table_s27_inspections_long.csv, table_s27_inspections_wide.csv,
inspection_office_by_state.csv and output/logs/inspections.txt.
"""
import pathlib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / 'data_raw' / 'osha_enforcement'
TAB = ROOT / 'output' / 'tables'
LOG = ROOT / 'output' / 'logs' / 'inspections.txt'
TREATED = ['CA', 'NY', 'MN', 'WA', 'OR']
LATER = {'IL', 'CT', 'RI'}
PROGRAMMED = {'H', 'I', 'K'}
STATES50 = set('AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ '
               'NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY'.split())

ins = pd.read_csv(RAW / 'inspections_warehousing_2016on.csv', dtype=str)
n_territory = int((~ins.SITE_STATE.isin(STATES50)).sum())
ins = ins[ins.SITE_STATE.isin(STATES50)]
emp = pd.read_csv(RAW / 'emphasis_codes_kept.csv', dtype=str)
assert not ins.ACTIVITY_NR.duplicated().any()
ins['open_date'] = pd.to_datetime(ins.OPEN_DATE.str[:10], format='%Y-%m-%d')
ins['year'] = ins.open_date.dt.year
ins['naics'] = ins.NAICS_CODE.str.strip()
ins['industry_group'] = np.select(
    [ins.naics.str.startswith('493'), ins.naics.str.startswith(('423', '424')), ins.naics.str.startswith('4541'),
     ins.naics.str.startswith('492')], ['warehousing', 'wholesale', 'electronic shopping', 'couriers'], 'other')
ins['state_plan_office'] = ins.REPORTING_ID.str[2].eq('5')
ins['programmed'] = ins.INSP_TYPE.isin(PROGRAMMED)
nep = set(emp.loc[emp.PROG_VALUE.str.strip().eq('WAREHOUSE23'), 'ACTIVITY_NR'])
local = set(emp.loc[emp.PROG_VALUE.str.contains('WARE', case=False, na=False) &
                    emp.PROG_VALUE.str.strip().ne('WAREHOUSE23'), 'ACTIVITY_NR'])
ins['nep_warehouse'] = ins.ACTIVITY_NR.isin(nep)
ins['local_warehouse'] = ins.ACTIVITY_NR.isin(local)

# Enforcement regime of each state, from the share of inspections by State Plan offices
office = ins.groupby('SITE_STATE').agg(inspections=('ACTIVITY_NR', 'size'),
                                       state_plan_share=('state_plan_office', 'mean')).reset_index()
office['regime'] = np.where(office.state_plan_share >= 0.5, 'State Plan', 'federal OSHA')
office.to_csv(TAB / 'inspection_office_by_state.csv', index=False)
regime = dict(zip(office.SITE_STATE, office.regime))


def state_group(s):
    if s in TREATED:
        return s
    if s in LATER:
        return 'later-acting'
    return 'comparison, ' + regime.get(s, 'federal OSHA')


ins['state_group'] = ins.SITE_STATE.map(state_group)
w = ins[ins.year.between(2016, 2025) & ins.industry_group.ne('other')]

ita = pd.read_parquet(ROOT / 'data' / 'ita_rows_2016_2025.parquet',
                      columns=['file_year', 'state', 'naics6', 'annual_average_employees', 'clean'])
ita = ita[ita.clean & (ita.annual_average_employees >= 100) & ita.state.isin(STATES50)]
ita['industry_group'] = np.select(
    [ita.naics6.str.startswith('493'), ita.naics6.str.startswith(('423', '424')),
     ita.naics6.str.startswith(('4541', '455')), ita.naics6.str.startswith('492')],
    ['warehousing', 'wholesale', 'electronic shopping', 'couriers'], 'other')
ita['state_group'] = ita.state.map(state_group)
sites = ita[ita.industry_group.ne('other')].groupby(['state_group', 'file_year']).size().rename('sites_100plus')

g = w.groupby(['state_group', 'year']).agg(inspections=('ACTIVITY_NR', 'size'), programmed=('programmed', 'sum'),
                                           nep_warehouse=('nep_warehouse', 'sum'),
                                           local_warehouse=('local_warehouse', 'sum'),
                                           state_plan_office=('state_plan_office', 'sum'))
g = g.join(sites.rename_axis(['state_group', 'year']), how='left').reset_index()
g['inspections_per_100_sites'] = 100 * g.inspections / g.sites_100plus
g['nep_per_100_sites'] = 100 * g.nep_warehouse / g.sites_100plus
g['nep_share'] = g.nep_warehouse / g.inspections
g.to_csv(TAB / 'table_s27_inspections_long.csv', index=False)
order = TREATED + ['comparison, federal OSHA', 'comparison, State Plan', 'later-acting']
wide = g.pivot(index='state_group', columns='year', values=['inspections', 'nep_warehouse', 'nep_per_100_sites'])
wide = wide.reindex(order)
wide.to_csv(TAB / 'table_s27_inspections_wide.csv')

with open(LOG, 'w') as f:
    f.write(f'inspections outside the 50 states and DC, dropped: {n_territory}\n')
    f.write(f'inspections 2016 to 2025 in the five industry groups: {len(w)}\n')
    f.write(f'inspections coded WAREHOUSE23: {int(ins.nep_warehouse.sum())}, opened from '
            f'{ins.loc[ins.nep_warehouse, "open_date"].min():%Y-%m-%d} to '
            f'{ins.loc[ins.nep_warehouse, "open_date"].max():%Y-%m-%d}\n')
    f.write(f'coded WAREHOUSE23 before 13 July 2023: '
            f'{int((ins.nep_warehouse & (ins.open_date < "2023-07-13")).sum())}\n')
    f.write('regime by state:\n' + office.sort_values('SITE_STATE').round(3).to_string(index=False) + '\n')
    nep_post = w[w.open_date >= '2023-07-13'].groupby('state_group').agg(
        inspections=('ACTIVITY_NR', 'size'), nep=('nep_warehouse', 'sum'), state_plan_office=('state_plan_office',
                                                                                             'sum'))
    nep_post['nep_share'] = nep_post.nep / nep_post.inspections
    f.write('13 July 2023 to 31 Dec 2025:\n' + nep_post.reindex(order).round(3).to_string() + '\n')
    f.write('wide table:\n' + wide.round(2).to_string() + '\n')
print(open(LOG).read())
