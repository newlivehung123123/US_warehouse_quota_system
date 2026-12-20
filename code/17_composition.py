"""Recording and composition checks for Table 3 and Tables S16 to S18.

  density   share of site-years just below the employee threshold of the stack (90 to 99 employees, 240 to 249
            in Minnesota) among site-years within 20 employees of the threshold, by year employee count, all
            sites in the industries the law of the stack covers
  exit      probability that a covered site files no Form 300A in the next year (years 2018 to 2024)
  logs      log employees and log hours of covered sites, unit and stack-by-year effects

Estimator for density and exit. Difference in differences of means in every stack (treated state, years after
the law against years before, minus the same change in comparison states), pooled over stacks with weights
equal to the treated site-years of the stack. Partial years are excluded. Log outcomes use specs.ols_fe as in
14_main_estimates.py. Inference is randomisation inference over the 9,999 state draws in
output/inference/ri_assignments.csv.
"""
import os
for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(v, '1')
import pathlib
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ppml_panel as pp  # noqa: E402
import specs as sp  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / 'output' / 'composition'
OUT.mkdir(parents=True, exist_ok=True)
THRESH = {'CA': 100, 'NY': 100, 'MN': 250, 'WA': 100, 'OR': 100}


def load():
    a = pd.read_parquet(ROOT / 'data' / 'analysis.parquet')
    a = a[a['role'].isin(['treated', 'comparison']) & a['year'].between(2018, 2025)].copy()
    a['period'] = np.where(a['event_time'] < 0, 'pre', np.where(a['post_full'] == 1, 'post', 'partial'))
    return a


def density_rows(a):
    d = a[a['core_industry']].copy()
    t = d['stack'].map(THRESH)
    d = d[(d['employees'] >= t - 20) & (d['employees'] < t + 20)].copy()
    t = d['stack'].map(THRESH)
    d['y'] = ((d['employees'] >= t - 10) & (d['employees'] < t)).astype(float)
    return d


def exit_rows(a):
    d = a[a['covered_site']].copy()
    nxt = set(zip(d['site_id'], d['stack'], d['year']))
    d['y'] = [0.0 if (s, k, y + 1) in nxt else 1.0 for s, k, y in zip(d['site_id'], d['stack'], d['year'])]
    return d[d['year'] <= 2024]


def sums(d):
    d = d[d['period'] != 'partial']
    g = d.groupby(['stack', 'state', 'period'])['y'].agg(['sum', 'count']).reset_index()
    return g


def did(g, assign):
    """Pooled difference in differences for one assignment {stack: state}, controls exclude every placebo state."""
    placebo = set(assign.values())
    out, wts, by = [], [], {}
    for k, s in assign.items():
        gk = g[g['stack'] == k]
        tr = gk[gk['state'] == s].set_index('period')
        co = gk[~gk['state'].isin(placebo)].groupby('period')[['sum', 'count']].sum()
        if not {'pre', 'post'} <= set(tr.index) or not {'pre', 'post'} <= set(co.index):
            continue
        m = lambda x, p: x.loc[p, 'sum'] / x.loc[p, 'count']  # noqa: E731
        est = (m(tr, 'post') - m(tr, 'pre')) - (m(co, 'post') - m(co, 'pre'))
        out.append(est)
        wts.append(tr.loc[['pre', 'post'], 'count'].sum())
        by[k] = est
    if not out:
        return np.nan, by
    return float(np.average(out, weights=wts)), by


def run_means():
    a = load()
    A = pd.read_csv(ROOT / 'output' / 'inference' / 'ri_assignments.csv')
    rows, draws = [], {}
    for name, d in [('density_below_threshold', density_rows(a)), ('exit_next_year', exit_rows(a))]:
        g = sums(d)
        actual = {k: k for k in sp.TREATED}
        # the state code of each treated stack is the stack name
        est, by = did(g, actual)
        ri = np.array([did(g, dict(zip(sp.TREATED, r[sp.TREATED])))[0] for _, r in A.iterrows()])
        ri = ri[~np.isnan(ri)]
        p = (1 + np.sum(np.abs(ri) >= abs(est))) / (len(ri) + 1)
        pre = d[(d['role'] == 'treated') & (d['period'] == 'pre')]['y'].mean()
        rows.append({'outcome': name, 'stack': 'pooled', 'estimate_pp': 100 * est, 'p_ri': p, 'ri_draws': len(ri),
                     'placebo_sd_pp': 100 * ri.std(), 'change_80_power_pp': 280 * ri.std(),
                     'treated_pre_mean_pct': 100 * pre,
                     'n_site_years': int((d['period'] != 'partial').sum()),
                     'n_treated_site_years': int(((d['role'] == 'treated') & (d['period'] != 'partial')).sum())})
        for k, v in by.items():
            rows.append({'outcome': name, 'stack': k, 'estimate_pp': 100 * v})
        draws[name] = ri
        print(name, round(100 * est, 2), 'pp, RI p', round(p, 4), {k: round(100 * v, 2) for k, v in by.items()},
              flush=True)
    pd.DataFrame(rows).to_csv(OUT / 'density_exit.csv', index=False)
    # band counts for the supplement, 10-employee bands within 50 employees of the threshold
    d = a[a['core_industry'] & (a['period'] != 'partial')].copy()
    t = d['stack'].map(THRESH)
    d = d[(d['employees'] >= t - 50) & (d['employees'] < t + 50)]
    d['band'] = ((d['employees'] - d['stack'].map(THRESH)) // 10 * 10).astype(int)
    d['group'] = np.where(d['role'] == 'treated', 'treated', 'comparison')
    b = d.groupby(['stack', 'group', 'period', 'band']).size().rename('site_years').reset_index()
    b.to_csv(OUT / 'threshold_bands.csv', index=False)


# --------------------------------------------------------------------------------------- log outcomes
_G = {}


def _init_logs():
    a = load()
    a = a[a['covered_site']].copy()
    a['log_employees'] = np.log(a['employees'])
    a['log_hours'] = np.log(a['hours'])
    a['one'] = 1.0
    P = pp.Panel(a, 'one', exposure='hours')
    _G['P'] = P
    _G['Y'] = {o: P.year_array(a[o]) for o in ['log_employees', 'log_hours']}


def log_fit(tr, keep):
    P = _G['P']
    w = sp.wing(P.stack_codes, tr, keep, len(P.stacks))
    D, names = sp.design(P, tr & keep, 'pooled')
    D, names = sp.drop_empty(D, names, P, keep)
    out = {}
    for o, Y in _G['Y'].items():
        r = sp.ols_fe(P, Y, D, names, w, keep)
        out[o] = r['coef'][names.index('treat_post')]
    return out


def log_draw(row):
    P = _G['P']
    st, stk = P.units['state_ref'].values, P.units['stack'].values
    amap = dict(zip(sp.TREATED, row))
    tr = np.array([amap[k] == s for k, s in zip(stk, st)])
    keep = ~np.isin(st, list(row)) | tr
    try:
        return log_fit(tr, keep)
    except np.linalg.LinAlgError:
        return {o: np.nan for o in _G['Y']}


def run_logs(procs=8):
    import multiprocessing as mp
    A = pd.read_csv(ROOT / 'output' / 'inference' / 'ri_assignments.csv')[sp.TREATED].values
    _init_logs()
    P = _G['P']
    tr = P.units['treated'].values.astype(bool)
    actual = log_fit(tr, np.ones(len(tr), bool))
    with mp.get_context('fork').Pool(procs) as pool:
        res = pool.map(log_draw, list(A), chunksize=50)
    R = pd.DataFrame(res)
    R.to_csv(OUT / 'log_outcomes_ri_draws.csv', index=False)
    rows = []
    for o, b in actual.items():
        v = R[o].dropna().values
        rows.append({'outcome': o, 'coef': b, 'pct': sp.pct(b),
                     'p_ri': (1 + np.sum(np.abs(v) >= abs(b))) / (len(v) + 1), 'ri_draws': len(v),
                     'change_80_power_pct': sp.pct(2.8 * v.std())})
    pd.DataFrame(rows).to_csv(OUT / 'log_outcomes.csv', index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == '__main__':
    {'means': run_means, 'logs': run_logs}[sys.argv[1]]()
