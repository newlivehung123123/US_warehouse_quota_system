"""Stacked PPML estimates for H1, H2a, H2b, H3b, H4a and H4b, event studies and composition outcomes.

Samples (set in the study design before estimation):
  covered sites in treated and comparison states, five stacks (H1, H2a, H2b)
  covered sites in the California and Minnesota stacks (H3b)
  small uncovered sites, five stacks (H4a)
  couriers, NAICS 492110, in the California, Oregon and Washington stacks (H4b)
Years 2018 to 2025, rows that pass the cleaning rule, Wing et al. (2024) weights recomputed on the units of
every estimation sample, standard errors clustered by state.

Writes output/estimates/main_estimates.csv, event_studies.csv and case_type_joint.csv.
"""
import pathlib
import sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ppml_panel as pp  # noqa: E402
import specs as sp  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
OUT = ROOT / 'output' / 'estimates'
OUT.mkdir(parents=True, exist_ok=True)

SAMPLES = {
    'covered': ('covered_site', sp.TREATED),
    'covered_ca_mn': ('covered_site', ['CA', 'MN']),
    'small_uncovered': ('small_uncovered', sp.TREATED),
    'courier': ('courier', ['CA', 'OR', 'WA']),
}


def sample(a, name, roles=('treated', 'comparison')):
    flag, stacks = SAMPLES[name]
    return a[a[flag] & a['role'].isin(roles) & a['stack'].isin(stacks) & a['year'].between(2018, 2025)]


def estimate(d, outcome, kind, exposure='hours', stacks_alone=None):
    P = pp.Panel(d, outcome, exposure=exposure)
    tr = P.units['treated'].values.astype(bool)
    keep = np.ones(len(tr), bool) if stacks_alone is None else P.units['stack'].isin(stacks_alone).values
    w = sp.wing(P.stack_codes, tr, keep, len(P.stacks))
    D, names = sp.design(P, tr & keep, kind)
    D, names = sp.drop_empty(D, names, P, keep)
    r = pp.fit(P, D, names, w=w, keep=keep)
    r['n_treated_units'] = int((tr & keep & P.keep).sum())
    r['n_treated_obs'] = int(P.obs[tr & keep & P.keep].sum())
    return r, P


def rows_of(r, **tags):
    out = []
    for j, nm in enumerate(r['names']):
        b, s = r['coef'][j], r['se'][j]
        out.append(dict(tags, term=nm, coef=b, se=s, pct=sp.pct(b), pct_lo=sp.pct(b - 1.96 * s),
                        pct_hi=sp.pct(b + 1.96 * s), p_cluster=2 * stats.norm.sf(abs(b / s)),
                        n_units=r['n_units'], n_obs=r['n_obs'], n_treated_units=r.get('n_treated_units'),
                        n_treated_obs=r.get('n_treated_obs'), n_clusters=r['n_clusters'],
                        converged=r['converged']))
    return out


def main():
    a = pd.read_parquet(DATA / 'analysis.parquet')
    a['log_employees'] = np.log(a['employees'])
    a['log_hours'] = np.log(a['hours'])
    a['one'] = 1.0
    res, ev = [], []

    cov = sample(a, 'covered')
    # H1 pooled and event study, DART and secondary outcomes
    for outcome in ['dart_cases', 'trc_cases', 'total_dafw_cases', 'total_djtr_cases', 'other_cases',
                    'djtr_other_cases', 'total_injuries']:
        r, _ = estimate(cov, outcome, 'pooled')
        res += rows_of(r, hypothesis='H1' if outcome == 'dart_cases' else 'secondary', sample='covered',
                       outcome=outcome, spec='pooled', stacks='all')
        r, _ = estimate(cov, outcome, 'event')
        ev += rows_of(r, sample='covered', outcome=outcome, stacks='pooled')
        for s in sp.TREATED:
            r, _ = estimate(cov, outcome, 'pooled', stacks_alone=[s])
            res += rows_of(r, hypothesis='by_stack', sample='covered', outcome=outcome, spec='pooled',
                           stacks=s)
            r, _ = estimate(cov, outcome, 'event', stacks_alone=[s])
            ev += rows_of(r, sample='covered', outcome=outcome, stacks=s)
        print('done', outcome, flush=True)

    # H2a and H2b
    r, _ = estimate(cov, 'dart_cases', 'amazon')
    res += rows_of(r, hypothesis='H2a', sample='covered', outcome='dart_cases', spec='amazon', stacks='all')
    r, _ = estimate(cov, 'dart_cases', 'industry')
    res += rows_of(r, hypothesis='H2b', sample='covered', outcome='dart_cases', spec='industry', stacks='all')

    # H4a and H4b
    for name, hyp in [('small_uncovered', 'H4a'), ('courier', 'H4b')]:
        d = sample(a, name)
        r, _ = estimate(d, 'dart_cases', 'pooled')
        res += rows_of(r, hypothesis=hyp, sample=name, outcome='dart_cases', spec='pooled', stacks='all')
        r, _ = estimate(d, 'dart_cases', 'event')
        ev += rows_of(r, sample=name, outcome='dart_cases', stacks='pooled')
        for s in SAMPLES[name][1]:
            r, _ = estimate(d, 'dart_cases', 'pooled', stacks_alone=[s])
            res += rows_of(r, hypothesis='by_stack', sample=name, outcome='dart_cases', spec='pooled', stacks=s)
        print('done', name, flush=True)

    # H3b, case types in California and Minnesota, one joint covariance
    cm = sample(a, 'covered_ca_mn')
    fits = {}
    for outcome in ['total_dafw_cases', 'djtr_other_cases', 'total_djtr_cases', 'other_cases']:
        r, _ = estimate(cm, outcome, 'pooled')
        fits[outcome] = r
        res += rows_of(r, hypothesis='H3b_type', sample='covered_ca_mn', outcome=outcome, spec='pooled',
                       stacks='CA+MN')
    joint = []
    for pair in [('djtr_other_cases', 'total_dafw_cases'), ('total_djtr_cases', 'total_dafw_cases'),
                 ('other_cases', 'total_dafw_cases')]:
        f1, f0 = fits[pair[0]], fits[pair[1]]
        V = pp.joint_cov([f1, f0])
        k1 = len(f1['names'])
        j1, j0 = f1['names'].index('treat_post'), f0['names'].index('treat_post')
        diff = f1['coef'][j1] - f0['coef'][j0]
        var = V[j1, j1] + V[k1 + j0, k1 + j0] - 2 * V[j1, k1 + j0]
        joint.append({'contrast': pair[0] + ' minus ' + pair[1], 'diff': diff, 'se': np.sqrt(var),
                      'p_cluster': 2 * stats.norm.sf(abs(diff / np.sqrt(var))),
                      'coef_1': f1['coef'][j1], 'coef_0': f0['coef'][j0]})
    pd.DataFrame(joint).to_csv(OUT / 'case_type_joint.csv', index=False)
    print(pd.DataFrame(joint).to_string(index=False))

    # H3b, days per case, PPML of capped days with cases as exposure
    for outcome, expo in [('dafw_days_cap', 'total_dafw_cases'), ('djtr_days_cap', 'total_djtr_cases')]:
        r, _ = estimate(cm, outcome, 'pooled', exposure=expo)
        res += rows_of(r, hypothesis='H3b_days', sample='covered_ca_mn', outcome=outcome + '_per_case',
                       spec='pooled', stacks='CA+MN')
        r, _ = estimate(cm[~cm['over_cap_any']], outcome, 'pooled', exposure=expo)
        res += rows_of(r, hypothesis='H3b_days_check', sample='covered_ca_mn_drop_over_cap',
                       outcome=outcome + '_per_case', spec='pooled', stacks='CA+MN')

    # Composition, log employees and log hours, weighted least squares with the same fixed effects
    for outcome in ['log_employees', 'log_hours']:
        P = pp.Panel(cov, 'one')
        tr = P.units['treated'].values.astype(bool)
        keep = np.ones(len(tr), bool)
        w = sp.wing(P.stack_codes, tr, keep, len(P.stacks))
        D, names = sp.design(P, tr, 'pooled')
        r = sp.ols_fe(P, P.year_array(cov[outcome]), D, names, w, keep)
        r['converged'] = True
        for j, nm in enumerate(r['names']):
            b, s = r['coef'][j], r['se'][j]
            res.append({'hypothesis': 'composition', 'sample': 'covered', 'outcome': outcome, 'spec': 'pooled_ols',
                        'stacks': 'all', 'term': nm, 'coef': b, 'se': s, 'pct': sp.pct(b),
                        'pct_lo': sp.pct(b - 1.96 * s), 'pct_hi': sp.pct(b + 1.96 * s),
                        'p_cluster': 2 * stats.norm.sf(abs(b / s)), 'n_units': r['n_units'], 'n_obs': r['n_obs'],
                        'n_clusters': r['n_clusters'], 'converged': True})

    out = pd.DataFrame(res)
    out.to_csv(OUT / 'main_estimates.csv', index=False)
    pd.DataFrame(ev).to_csv(OUT / 'event_studies.csv', index=False)
    show = out[out['hypothesis'].isin(['H1', 'H2a', 'H2b', 'H3b_type', 'H3b_days', 'H4a', 'H4b', 'composition'])]
    print(show[['hypothesis', 'outcome', 'term', 'coef', 'se', 'pct', 'p_cluster', 'n_units',
                'n_treated_units']].to_string(index=False))


if __name__ == '__main__':
    main()
