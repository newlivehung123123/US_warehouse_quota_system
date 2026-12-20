"""Check the concentrated PPML of ppml_panel.py against statsmodels GLM Poisson with dummy variables.

Uses a random subsample of covered sites in the California and Minnesota stacks. Writes
output/tables/check_ppml_validation.csv.
"""
import pathlib
import sys
import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ppml_panel as pp  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
TAB = ROOT / 'output' / 'tables'


def main():
    a = pd.read_parquet(DATA / 'analysis.parquet')
    a = a[a['covered_site'] & a['role'].isin(['treated', 'comparison']) & a['stack'].isin(['CA', 'MN'])
          & a['year'].between(2018, 2025)]
    rng = np.random.default_rng(7)
    units = a[['site_id', 'stack', 'treated']].drop_duplicates()
    pick = pd.concat([units[units['treated']].sample(300, random_state=1),
                      units[~units['treated']].sample(900, random_state=2)])
    d = a.merge(pick[['site_id', 'stack']], on=['site_id', 'stack']).reset_index(drop=True)
    uw = d[['site_id', 'stack', 'treated']].drop_duplicates().reset_index(drop=True)
    uw['w'] = pp.wing_weights(uw)
    d = d.merge(uw[['site_id', 'stack', 'w']], on=['site_id', 'stack'])

    rows = []
    for wname in ['none', 'wing']:
        wt = None if wname == 'none' else 'w'
        P = pp.Panel(d, 'dart_cases', weight=wt)
        tr = P.unit_array(d['treated'].astype(float))
        post = P.year_array(d['post_full'].astype(float))
        part = P.year_array(d['partial_year'].astype(float))
        D = np.stack([tr[:, None] * post, tr[:, None] * part])
        r = pp.fit(P, D, ['treat_post', 'treat_partial'])

        # statsmodels with dummies, on units with positive totals
        dd = d[d['hours'] > 0].copy()
        dd['unit'] = dd['site_id'].astype(str) + '|' + dd['stack']
        tot = dd.groupby('unit')['dart_cases'].transform('sum')
        dd = dd[tot > 0].reset_index(drop=True)
        dd['treat_post'] = (dd['treated'] & dd['post_full']).astype(float)
        dd['treat_partial'] = (dd['treated'] & dd['partial_year']).astype(float)
        sy = pd.get_dummies(dd['stack'] + '_' + dd['year'].astype(str), drop_first=False, dtype=float)
        sy = sy[[c for c in sy.columns if not c.endswith('_2018')]]
        ud = pd.get_dummies(dd['unit'], dtype=float)
        X = pd.concat([dd[['treat_post', 'treat_partial']], sy, ud], axis=1)
        fw = None if wt is None else dd['w'].values
        m = sm.GLM(dd['dart_cases'].values, X.values, family=sm.families.Poisson(),
                   offset=np.log(dd['hours'].values), freq_weights=fw)
        G = dd['state_ref'].nunique()
        f = m.fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(dd['state_ref'])[0],
                                                'use_correction': False}, tol=1e-12, maxiter=200)
        for j, nm in enumerate(['treat_post', 'treat_partial']):
            rows.append({'weights': wname, 'term': nm, 'coef_concentrated': r['coef'][j],
                         'coef_statsmodels': f.params[j],
                         'se_concentrated': r['se'][j] / np.sqrt(G / (G - 1)),
                         'se_statsmodels': f.bse[j], 'iterations': r['iter'], 'converged': r['converged']})
    out = pd.DataFrame(rows)
    out['coef_diff'] = out['coef_concentrated'] - out['coef_statsmodels']
    out['se_ratio'] = out['se_concentrated'] / out['se_statsmodels']
    out.to_csv(TAB / 'check_ppml_validation.csv', index=False)
    print(out.to_string(index=False))


if __name__ == '__main__':
    main()
