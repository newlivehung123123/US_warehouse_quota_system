"""H3a, bunching of recorded rates just below the injury trigger (Kleven, 2016).

Ratio: site TRC rate over the trigger, the trigger from the previous year's national SOII warehousing rate
(x 1.5, California rule) or the previous year's national rate of the site's industry (x 1.3, Minnesota rule).
Sites with 100 or more employees in the year. Ratios in (0, 3], bins of 0.05. The counterfactual is a degree-7
polynomial fitted to bin counts outside the excluded interval [0.90, 1.00). Excess mass b is the observed count
in the excluded interval minus the counterfactual count, over the counterfactual count.

Groups and timing. Covered sites in California and Minnesota (trigger), covered sites in New York, Oregon and
Washington (no trigger, ratio on the California rule), comparison-state sites in the California and Minnesota
stacks. Years before the law of the stack against full years after the law. H3a statistic is the change in b in
the trigger group minus the change in comparison states, with randomisation inference that assigns the
California and Minnesota laws to the comparison states drawn in output/inference/ri_assignments.csv.
"""
import pathlib
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import specs as sp  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / 'output' / 'bunching'
OUT.mkdir(parents=True, exist_ok=True)
EDGES = np.round(np.arange(0, 3.0001, 0.05), 4)
MID = (EDGES[:-1] + EDGES[1:]) / 2
DEG = 7


def counts(r):
    r = r[(r > 0) & (r <= 3)]
    return np.histogram(r, bins=EDGES)[0].astype(float)


def excess(c, lo=0.90, hi=1.00, deg=DEG, out_lo=None, out_hi=None):
    """Excess mass in [lo, hi) relative to a polynomial fitted outside [lo, hi) (or outside [out_lo, out_hi))."""
    ex = (MID >= lo) & (MID < hi)
    fit_out = ~ex if out_lo is None else ~((MID >= out_lo) & (MID < out_hi))
    x = (MID - 1.0)
    coef = np.polyfit(x[fit_out], c[fit_out], deg)
    cf = np.polyval(coef, x)
    C = cf[ex].sum()
    return (c[ex].sum() - C) / C if C > 0 else np.nan, cf


def prepare(ratio_ca='ratio_ca_rule_us_trc_prev', ratio_mn='ratio_mn_rule_us_trc_prev', min_emp=100):
    a = pd.read_parquet(ROOT / 'data' / 'analysis.parquet')
    a = a[a['year'].between(2018, 2025) & (a['employees'] >= min_emp)]
    a['ratio'] = np.where(a['stack'] == 'MN', a[ratio_mn], a[ratio_ca])
    a['period'] = np.where(a['event_time'] < 0, 'pre', np.where(a['post_full'] == 1, 'post', 'partial'))
    return a


def groups(a):
    cov = a[a['covered_site']]
    g = {
        'trigger_CA_MN': cov[(cov['role'] == 'treated') & cov['stack'].isin(['CA', 'MN'])],
        'trigger_CA': cov[(cov['role'] == 'treated') & (cov['stack'] == 'CA')],
        'trigger_MN': cov[(cov['role'] == 'treated') & (cov['stack'] == 'MN')],
        'no_trigger_NY_OR_WA': cov[(cov['role'] == 'treated') & cov['stack'].isin(['NY', 'OR', 'WA'])],
        'comparison_states': cov[(cov['role'] == 'comparison') & cov['stack'].isin(['CA', 'MN'])],
        'uncovered_CA_MN': a[(a['role'] == 'treated') & a['stack'].isin(['CA', 'MN'])
                             & ~a['covered_site'] & (a['placebo_naics'] | a['small_uncovered'])],
    }
    return g


def change(d, **kw):
    bp, _ = excess(counts(d.loc[d['period'] == 'pre', 'ratio'].values), **kw)
    bq, _ = excess(counts(d.loc[d['period'] == 'post', 'ratio'].values), **kw)
    return bp, bq, bq - bp


def table(a, label, **kw):
    g = groups(a)
    rows = []
    for k, d in g.items():
        bp, bq, db = change(d, **kw)
        rows.append({'spec': label, 'group': k, 'b_pre': bp, 'b_post': bq, 'change': db,
                     'n_pre': int((d['period'] == 'pre').sum()), 'n_post': int((d['period'] == 'post').sum()),
                     'n_sites': d['site_id'].nunique()})
    t = pd.DataFrame(rows).set_index('group')
    for ctrl in ['comparison_states', 'no_trigger_NY_OR_WA', 'uncovered_CA_MN']:
        rows.append({'spec': label, 'group': 'DiD_vs_' + ctrl,
                     'change': t.loc['trigger_CA_MN', 'change'] - t.loc[ctrl, 'change']})
    return pd.DataFrame(rows)


def bootstrap(a, B=999, seed=20261219, **kw):
    """Site bootstrap of the two difference-in-differences of excess mass."""
    rng = np.random.default_rng(seed)
    g = groups(a)
    keys = ['trigger_CA_MN', 'comparison_states', 'no_trigger_NY_OR_WA']
    data = {}
    for k in keys:
        d = g[k][['site_id', 'stack', 'period', 'ratio']].copy()
        d['u'] = pd.factorize(d['site_id'].astype(str) + '|' + d['stack'])[0]
        data[k] = d
    out = []
    for _ in range(B):
        ch = {}
        for k, d in data.items():
            nu = d['u'].max() + 1
            draw = np.bincount(rng.integers(0, nu, nu), minlength=nu)
            wt = draw[d['u'].values]
            r, per = d['ratio'].values, d['period'].values
            res = []
            for p in ['pre', 'post']:
                m = (per == p) & (r > 0) & (r <= 3)
                c = np.histogram(r[m], bins=EDGES, weights=wt[m])[0].astype(float)
                res.append(excess(c, **kw)[0])
            ch[k] = res[1] - res[0]
        out.append({'DiD_vs_comparison_states': ch['trigger_CA_MN'] - ch['comparison_states'],
                    'DiD_vs_no_trigger_NY_OR_WA': ch['trigger_CA_MN'] - ch['no_trigger_NY_OR_WA']})
    return pd.DataFrame(out)


def ri(a, **kw):
    """Placebo trigger laws in comparison states, using the state draws of the stacked randomisation."""
    A = pd.read_csv(ROOT / 'output' / 'inference' / 'ri_assignments.csv')
    cs = groups(a)['comparison_states']
    r, per, st, stk = cs['ratio'].values, cs['period'].values, cs['state'].values, cs['stack'].values
    ok = (r > 0) & (r <= 3)
    # bin index once
    bi = np.clip(np.searchsorted(EDGES, r, side='left') - 1, 0, len(MID) - 1)
    bi = np.where(r == EDGES[0], -1, bi)
    states = np.unique(st)
    S = {s: i for i, s in enumerate(states)}
    si = np.array([S[s] for s in st])
    # counts by state, stack, period and bin
    C = np.zeros((len(states), 2, 2, len(MID)))
    for k_, s_ in enumerate(['CA', 'MN']):
        for p_, p in enumerate(['pre', 'post']):
            m = ok & (stk == s_) & (per == p)
            np.add.at(C, (si[m], k_, p_, bi[m]), 1.0)
    out = []
    for _, row in A.iterrows():
        sca, smn = S.get(row['CA']), S.get(row['MN'])
        placebo = {row[x] for x in sp.TREATED}
        ctrl = np.array([s not in placebo for s in states])
        tr = np.zeros((2, 2, len(MID)))
        if sca is not None:
            tr[0] = C[sca, 0]
        if smn is not None:
            tr[1] = C[smn, 1]
        cc = C[ctrl].sum(0)
        t_ch = excess(tr[:, 1].sum(0), **kw)[0] - excess(tr[:, 0].sum(0), **kw)[0]
        c_ch = excess(cc[:, 1].sum(0), **kw)[0] - excess(cc[:, 0].sum(0), **kw)[0]
        out.append({'draw': row['draw'], 'DiD_vs_comparison_states': t_ch - c_ch, 'trigger_change': t_ch,
                    'n_tr_pre': tr[:, 0].sum(), 'n_tr_post': tr[:, 1].sum()})
    return pd.DataFrame(out)


def main():
    a = prepare()
    base = table(a, 'baseline')
    specs_ = [base]
    # S20, placebo thresholds and excluded windows; S21, other trigger rates and benchmarks
    for lo, hi, lab in [(0.85, 1.00, 'window_0.85'), (0.95, 1.00, 'window_0.95'), (0.70, 0.80, 'placebo_0.8'),
                        (1.10, 1.20, 'placebo_1.2'), (0.50, 0.60, 'placebo_0.6')]:
        specs_.append(table(a, lab, lo=lo, hi=hi))
    specs_.append(table(a, 'excl_above_0.9_1.1', out_lo=0.90, out_hi=1.10))
    for deg in [5, 9]:
        specs_.append(table(a, 'degree_%d' % deg, deg=deg))
    for rc, rm, lab in [('ratio_ca_rule_us_dart_prev', 'ratio_mn_rule_us_dart_prev', 'dart_trigger'),
                        ('ratio_ca_rule_us_trc_curr', 'ratio_mn_rule_us_trc_curr', 'current_year_benchmark'),
                        ('ratio_ca_rule_ca_trc_prev', 'ratio_mn_rule_mn_trc_prev', 'state_benchmark')]:
        specs_.append(table(prepare(rc, rm), lab))
    # pre-period placebo, 2018 and 2019 against 2020 and 2021, CA stack only
    pre = a[a['year'] <= 2021].copy()
    pre['period'] = np.where(pre['year'] <= 2019, 'pre', 'post')
    specs_.append(table(pre[pre['stack'] == 'CA'], 'pre_law_placebo_2018_19_vs_2020_21_CA'))
    res = pd.concat(specs_, ignore_index=True)
    res.to_csv(OUT / 'bunching_estimates.csv', index=False)
    print(res[res['spec'] == 'baseline'].to_string(index=False))
    print(res[res['group'].str.startswith('DiD')].pivot(index='spec', columns='group', values='change').round(3))

    bs = bootstrap(a)
    bs.to_csv(OUT / 'bunching_bootstrap.csv', index=False)
    print('bootstrap SE', bs.std().round(4).to_dict())

    # histogram data for Figure 2
    g = groups(a)['trigger_CA_MN']
    rows = []
    for p in ['pre', 'post']:
        c = counts(g.loc[g['period'] == p, 'ratio'].values)
        b, cf = excess(c)
        for m, o, f in zip(MID, c, cf):
            rows.append({'period': p, 'mid': m, 'count': o, 'counterfactual': f, 'excess': b})
    pd.DataFrame(rows).to_csv(OUT / 'figure2_histogram.csv', index=False)

    if (ROOT / 'output' / 'inference' / 'ri_assignments.csv').exists():
        r = ri(a)
        r.to_csv(OUT / 'bunching_ri.csv', index=False)
        obs = base.set_index('group').loc['DiD_vs_comparison_states', 'change']
        v = r['DiD_vs_comparison_states'].dropna()
        p = (1 + np.sum(np.abs(v) >= abs(obs))) / (len(v) + 1)
        print('RI p', p, 'draws', len(v), 'placebo SD', v.std(), 'power 2.8 SD', 2.8 * v.std())


if __name__ == '__main__':
    main()
