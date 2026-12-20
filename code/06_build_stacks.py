"""Build the site-year panel and the five stacks of the stacked difference-in-differences design.

Coverage follows the statutes (industry lists and size thresholds in LAWS below) and is fixed at the reference year,
the last full year before every law (intent to treat). A site enters a stack only if the site has a row
that passes the cleaning rule in the reference year. Writes data/panel_site_year.parquet and
data/stacks.parquet, and stack counts to output/tables/.
"""
import pathlib
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
TAB = ROOT / 'output' / 'tables'
TAB.mkdir(parents=True, exist_ok=True)

STATES50 = set('AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ '
               'NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY'.split())
TREATED = ['CA', 'NY', 'MN', 'WA', 'OR']
LATER = {'IL', 'CT', 'RI'}
COMPARISON = STATES50 - set(TREATED) - LATER
assert len(STATES50) == 51 and len(COMPARISON) == 43


def wholesale(n, excl=()):
    return n.str.startswith(('423', '424')) & ~n.isin(excl)


LAWS = {
    'CA': dict(T=2022, thr=100, partial=False, triggers=True,
               cover=lambda n: n.eq('493110') | wholesale(n) | n.eq('454110')),
    'NY': dict(T=2023, thr=100, partial=True, triggers=False,
               cover=lambda n: (n.str.startswith('493') & n.ne('493130')) | wholesale(n) | n.eq('454110')
               | n.eq('492110')),
    'MN': dict(T=2023, thr=250, partial=True, triggers=True,
               cover=lambda n: n.eq('493110') | wholesale(n) | n.eq('454110') | n.eq('492110')),
    'WA': dict(T=2024, thr=100, partial=True, triggers=False,
               cover=lambda n: (n.str.startswith('493') & n.ne('493130')) | wholesale(n) | n.eq('454110')),
    'OR': dict(T=2025, thr=100, partial=False, triggers=False,
               cover=lambda n: (n.str.startswith('493') & ~n.isin(['493120', '493130']))
               | wholesale(n, ['423450', '424210', '424490', '424810', '424820']) | n.eq('454110')),
}


def employer_totals(r):
    """Statewide employment of every employer, joining rows that share an EIN, a company name or an
    Amazon name within one state. Returns a Series aligned with r."""
    r = r.reset_index(drop=True)
    keys = pd.concat([
        pd.DataFrame({'i': r.index, 'k': 'E|' + r['state'] + '|' + r['ein9']})[r['ein9'].ne('').values],
        pd.DataFrame({'i': r.index, 'k': 'C|' + r['state'] + '|' + r['company_norm']})[
            (r['company_norm'].str.len() >= 3).values],
        pd.DataFrame({'i': r.index, 'k': 'A|' + r['state']})[r['amazon'].values],
    ])
    kid = pd.factorize(keys['k'])[0] + len(r)
    n = int(kid.max()) + 1 if len(keys) else len(r)
    g = coo_matrix((np.ones(len(keys)), (keys['i'].values, kid)), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    emp = r['employees'].clip(lower=0).fillna(0)
    return emp.groupby(lab[:len(r)]).transform('sum').values, lab[:len(r)]


def main():
    cols = ['row_key', 'file_year', 'state', 'naics6', 'company_name', 'establishment_name', 'company_norm',
            'ein9', 'zip5', 'amazon', 'annual_average_employees', 'total_hours_worked', 'total_deaths',
            'total_dafw_cases', 'total_djtr_cases', 'total_other_cases', 'total_dafw_days', 'total_djtr_days',
            'total_injuries', 'clean', 'core_industry']
    d = pd.read_parquet(DATA / 'ita_rows_2016_2025.parquet', columns=cols)
    d = d.merge(pd.read_parquet(DATA / 'site_links.parquet', columns=['row_key', 'site_id']), on='row_key')
    d = d[d['state'].isin(STATES50)].copy()
    d = d.rename(columns={'file_year': 'year', 'annual_average_employees': 'employees',
                          'total_hours_worked': 'hours'})
    d['dart_cases'] = d['total_dafw_cases'] + d['total_djtr_cases']
    d['trc_cases'] = d['total_deaths'] + d['dart_cases'] + d['total_other_cases']
    d['days'] = d['total_dafw_days'] + d['total_djtr_days']
    k = 200000 / d['hours'].where(d['hours'] > 0)
    for v, c in [('dart', 'dart_cases'), ('trc', 'trc_cases'), ('dafw', 'total_dafw_cases'),
                 ('djtr', 'total_djtr_cases'), ('other', 'total_other_cases'), ('injury', 'total_injuries')]:
        d[v + '_rate'] = d[c] * k
    d['days_per_case'] = d['days'] / d['dart_cases'].where(d['dart_cases'] > 0)
    d.drop(columns=['row_key']).to_parquet(DATA / 'panel_site_year.parquet', index=False)

    stacks, counts = [], []
    for s, law in LAWS.items():
        T, ref = law['T'], law['T'] - 1
        r = d[d['year'] == ref].copy()
        in_list = law['cover'](r['naics6'])
        emp_tot, emp_lab = employer_totals(r[in_list & (r['employees'] > 0)])
        r['employer_emp_state'] = 0.0
        r.loc[in_list & (r['employees'] > 0), 'employer_emp_state'] = emp_tot
        r['in_list'] = in_list
        r['role'] = np.select([r['state'].eq(s), r['state'].isin(COMPARISON), r['state'].isin(LATER)],
                              ['treated', 'comparison', 'later_acting'], '')
        r = r[(r['role'] != '') & r['clean']]
        r['covered_site'] = r['in_list'] & (r['employees'] >= law['thr'])
        r['covered_statewide'] = r['in_list'] & ((r['employees'] >= law['thr'])
                                                 | (r['employer_emp_state'] >= 1000))
        r['small_uncovered'] = r['in_list'] & (r['employees'] < law['thr']) & (r['employer_emp_state'] < 1000)
        r['courier'] = r['naics6'].eq('492110')
        r['placebo_naics'] = r['naics6'].str.startswith('493') & ~r['in_list']
        r = r[r['in_list'] | r['courier'] | r['placebo_naics']]
        ref_cols = r[['site_id', 'state', 'naics6', 'employees', 'employer_emp_state', 'amazon', 'role',
                      'in_list', 'covered_site', 'covered_statewide', 'small_uncovered', 'courier',
                      'placebo_naics']].rename(columns={'state': 'state_ref', 'naics6': 'naics_ref',
                                                        'employees': 'employees_ref', 'amazon': 'amazon_ref'})
        st = d[d['site_id'].isin(ref_cols['site_id'])].merge(ref_cols, on='site_id')
        st = st[st['state'] == st['state_ref']].copy()
        st['stack'] = s
        st['law_year'] = T
        st['event_time'] = st['year'] - T
        st['partial_year'] = law['partial'] & (st['year'] == T)
        st['post_full'] = st['year'] >= (T + 1 if law['partial'] else T)
        st['treated'] = st['role'] == 'treated'
        st['industry_group'] = np.where(st['naics_ref'].str.startswith('493') | st['naics_ref'].eq('454110'),
                                        'warehousing_and_ecommerce',
                                        np.where(st['naics_ref'].str.startswith(('423', '424')), 'wholesale',
                                                 np.where(st['naics_ref'].eq('492110'), 'courier', 'other')))
        stacks.append(st)
        for sample in ['covered_site', 'covered_statewide', 'small_uncovered', 'courier']:
            for role in ['treated', 'comparison', 'later_acting']:
                u = ref_cols[ref_cols[sample] & (ref_cols['role'] == role)]
                counts.append({'stack': s, 'law_year': T, 'reference_year': ref, 'sample': sample, 'role': role,
                               'sites': len(u), 'amazon_sites': int(u['amazon_ref'].sum()),
                               'employees_ref': int(u['employees_ref'].sum())})

    st = pd.concat(stacks, ignore_index=True)
    # Wing et al. (2024) corrective weights, by sample, treated against comparison states.
    c = pd.DataFrame(counts)
    for sample in ['covered_site', 'covered_statewide', 'small_uncovered', 'courier']:
        use_stacks = ['CA', 'OR', 'WA'] if sample == 'courier' else TREATED
        cc = c[(c['sample'] == sample) & c['stack'].isin(use_stacks)].pivot(index='stack', columns='role',
                                                                           values='sites')
        nd, nc = cc['treated'].sum(), cc['comparison'].sum()
        wc = (cc['treated'] / nd) / (cc['comparison'] / nc)
        w = np.where(st['role'] == 'treated', 1.0, st['stack'].map(wc))
        inside = st[sample] & st['stack'].isin(use_stacks) & st['role'].isin(['treated', 'comparison'])
        st['w_' + sample] = np.where(inside, w, np.nan)
        c.loc[(c['sample'] == sample) & (c['role'] == 'comparison'), 'wing_weight'] = \
            c.loc[(c['sample'] == sample) & (c['role'] == 'comparison'), 'stack'].map(wc)
    st.to_parquet(DATA / 'stacks.parquet', index=False)
    c.to_csv(TAB / 'stack_counts.csv', index=False)
    print(c[c['sample'].eq('covered_site')].to_string(index=False))
    print('stack rows', len(st), 'sites', st.groupby('stack')['site_id'].nunique().to_dict())


if __name__ == '__main__':
    main()
