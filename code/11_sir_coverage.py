"""Check whether the OSHA Severe Injury Reports cover enough New York sites for Table S28.

Employers under federal OSHA must report every work-related hospitalisation, amputation or loss of an eye
within 24 hours. State Plan states, California, Minnesota, Oregon and Washington among them, keep their own
reports, and the file holds few of them. A report is matched to a Form 300A site of the same year when the
state and ZIP code agree and either the house number agrees with an address similarity of 85 or more, or the
name similarity is 90 or more. Names and addresses use the normalisers of 04_parse_ita.py.
Writes output/tables/table_s28_sir_coverage.csv, sir_by_state_year.csv and output/logs/sir_coverage.txt.
"""
import importlib.util
import pathlib
import numpy as np
import pandas as pd
from rapidfuzz import fuzz

ROOT = pathlib.Path(__file__).resolve().parents[1]
TAB = ROOT / 'output' / 'tables'
LOG = ROOT / 'output' / 'logs' / 'sir_coverage.txt'
spec = importlib.util.spec_from_file_location('parse_ita', ROOT / 'code' / '04_parse_ita.py')
pi = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pi)

TREATED = ['CA', 'NY', 'MN', 'WA', 'OR']
LATER = {'IL', 'CT', 'RI'}
NAME = {'ALABAMA': 'AL', 'ALASKA': 'AK', 'ARIZONA': 'AZ', 'ARKANSAS': 'AR', 'CALIFORNIA': 'CA', 'COLORADO': 'CO',
        'CONNECTICUT': 'CT', 'DELAWARE': 'DE', 'DISTRICT OF COLUMBIA': 'DC', 'FLORIDA': 'FL', 'GEORGIA': 'GA',
        'HAWAII': 'HI', 'IDAHO': 'ID', 'ILLINOIS': 'IL', 'INDIANA': 'IN', 'IOWA': 'IA', 'KANSAS': 'KS',
        'KENTUCKY': 'KY', 'LOUISIANA': 'LA', 'MAINE': 'ME', 'MARYLAND': 'MD', 'MASSACHUSETTS': 'MA',
        'MICHIGAN': 'MI', 'MINNESOTA': 'MN', 'MISSISSIPPI': 'MS', 'MISSOURI': 'MO', 'MONTANA': 'MT',
        'NEBRASKA': 'NE', 'NEVADA': 'NV', 'NEW HAMPSHIRE': 'NH', 'NEW JERSEY': 'NJ', 'NEW MEXICO': 'NM',
        'NEW YORK': 'NY', 'NORTH CAROLINA': 'NC', 'NORTH DAKOTA': 'ND', 'OHIO': 'OH', 'OKLAHOMA': 'OK',
        'OREGON': 'OR', 'PENNSYLVANIA': 'PA', 'RHODE ISLAND': 'RI', 'SOUTH CAROLINA': 'SC', 'SOUTH DAKOTA': 'SD',
        'TENNESSEE': 'TN', 'TEXAS': 'TX', 'UTAH': 'UT', 'VERMONT': 'VT', 'VIRGINIA': 'VA', 'WASHINGTON': 'WA',
        'WEST VIRGINIA': 'WV', 'WISCONSIN': 'WI', 'WYOMING': 'WY'}

sir = pd.read_csv(ROOT / 'data_raw' / 'severe_injury' / 'extracted' / 'January2015toDecember2025.csv', dtype=str,
                  encoding='latin-1', keep_default_na=False)
sir['state'] = sir.State.str.strip().str.upper().map(NAME)
sir['year'] = pd.to_datetime(sir.EventDate, format='%m/%d/%Y', errors='coerce').dt.year
sir['naics'] = sir['Primary NAICS'].str.strip()
sir = sir[sir.state.notna() & sir.naics.str.startswith(pi.CORE) & sir.year.between(2016, 2025)].copy()
sir['zip5'] = pi.zip5(sir.Zip)
sir['addr_norm'] = sir.Address1.map(pi.norm_addr)
sir['house_no'] = sir.addr_norm.str.extract(r'^(\d+)', expand=False).fillna('')
sir['name_norm'] = sir.Employer.map(pi.norm_name)
sir['amazon'] = sir.Employer.str.contains(pi.AMAZON)
for c in ('Hospitalized', 'Amputation'):
    sir[c] = pd.to_numeric(sir[c], errors='coerce').fillna(0)

ita = pd.read_parquet(ROOT / 'data' / 'ita_rows_2016_2025.parquet',
                      columns=['row_key', 'file_year', 'state', 'zip5', 'addr_norm', 'house_no', 'name_norm',
                               'company_norm', 'annual_average_employees', 'clean', 'core_industry'])
ita = ita[ita.core_industry & ita.zip5.ne('')]
cand = sir.reset_index().merge(ita, left_on=['state', 'zip5', 'year'], right_on=['state', 'zip5', 'file_year'],
                               suffixes=('', '_ita'))
addr = [fuzz.token_set_ratio(a, b) for a, b in zip(cand.addr_norm, cand.addr_norm_ita)]
name = [max(fuzz.token_set_ratio(a, b), fuzz.token_set_ratio(a, c)) for a, b, c in
        zip(cand.name_norm, cand.name_norm_ita, cand.company_norm)]
cand['addr_score'], cand['name_score'] = addr, name
cand['ok'] = ((cand.house_no.ne('') & cand.house_no.eq(cand.house_no_ita) & (cand.addr_score >= 85)) |
              (cand.name_score >= 90))
cand = cand[cand.ok].sort_values(['index', 'addr_score', 'name_score'], ascending=[True, False, False])
best = cand.drop_duplicates('index').set_index('index')
sir['row_key'] = best['row_key']
sir['ita_employees'] = best['annual_average_employees']
sir['ita_clean'] = best['clean']
sir['matched'] = sir.row_key.notna()
sir['matched_100plus'] = sir.matched & (sir.ita_employees >= 100) & sir.ita_clean.eq(True)
sir['FederalState'] = sir.FederalState.astype(str)


def group(s):
    if s in TREATED:
        return s
    if s in LATER:
        return 'later-acting'
    return 'comparison'


sir['state_group'] = sir.state.map(group)
by = sir.groupby(['state', 'year']).agg(reports=('ID', 'size'), federal=('FederalState', lambda x: (x == '1').sum()),
                                        hospitalised=('Hospitalized', 'sum'), amputations=('Amputation', 'sum'),
                                        matched=('matched', 'sum'), amazon=('amazon', 'sum')).reset_index()
by.to_csv(TAB / 'sir_by_state_year.csv', index=False)

cov = ita[ita.clean & (ita.annual_average_employees >= 100)].copy()
cov['state_group'] = cov.state.map(group)
hit = sir[sir.matched_100plus].groupby('row_key').size().rename('sir_reports')
cov = cov.merge(hit, left_on='row_key', right_index=True, how='left').fillna({'sir_reports': 0})
cov['any_sir'] = cov.sir_reports > 0
t = cov.groupby(['state_group', 'file_year']).agg(sites_100plus=('row_key', 'size'),
                                                   sites_with_report=('any_sir', 'sum'),
                                                   reports_matched=('sir_reports', 'sum')).reset_index()
r = sir.groupby(['state_group', 'year']).agg(reports=('ID', 'size'), reports_matched=('matched', 'sum'),
                                             reports_matched_100plus=('matched_100plus', 'sum')).reset_index()
t = t.drop(columns='reports_matched').merge(r.rename(columns={'year': 'file_year'}), on=['state_group', 'file_year'],
                                            how='outer')
t['share_sites_with_report'] = t.sites_with_report / t.sites_100plus
t['share_reports_matched'] = t.reports_matched / t.reports
t = t[t.state_group.isin(['NY', 'comparison', 'later-acting', 'CA', 'MN', 'OR', 'WA'])]
t.to_csv(TAB / 'table_s28_sir_coverage.csv', index=False)

with open(LOG, 'w') as f:
    f.write(f'reports 2016 to 2025 in NAICS 423, 424, 4541, 492 and 493: {len(sir)}\n')
    f.write('reports by state group and FederalState flag:\n' +
            pd.crosstab(sir.state_group, sir.FederalState).to_string() + '\n')
    f.write(t.round(3).to_string(index=False) + '\n')
    ny = cov[(cov.state == 'NY') & cov.file_year.between(2018, 2025)]
    f.write(f'NY site-years 2018 to 2025 with 100+ employees: {len(ny)}, with any matched report: '
            f'{int(ny.any_sir.sum())}\n')
    f.write(f'NY reports matched to Amazon names: {int(sir[(sir.state == "NY")].amazon.sum())}\n')
    f.write('match scores of accepted pairs, quantiles of name and address scores:\n' +
            best[['name_score', 'addr_score']].describe().round(1).to_string() + '\n')
print(open(LOG).read())
