"""Site-specific linear trends (Table S29). Not in the original design, added as a robustness check on 2026-12-19.

Every site gets its own linear trend over 2018 to 2025 as well as its own fixed effect, in the stacked PPML
(ppml_panel.fit_trend) and in least squares of the DART rate per 100 full-time workers. A site trend needs
at least three observed years, and in the PPML a site whose DART cases all fall in its first or its last
observed year has an infinite trend and is dropped (ppml_panel.trend_sample). The baseline PPML is
re-estimated on the same sites so that the trend is the only change.

Stages
  estimates  pooled estimates for H1, H2a, H2b, H4a and H4b, and H1 for every law alone
  ri         randomisation inference with the first n assignments of output/inference/ri_assignments.csv
  summary    p-values from the randomisation draws

Writes output/robustness/site_trends.csv, site_trend_ri_draws/ and site_trends_summary.csv.
"""
import os
for _v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']:
    os.environ[_v] = '1'
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ppml_panel as pp  # noqa: E402
import specs as sp  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / 'output' / 'robustness'
DRAWS = OUT / 'site_trend_ri_draws'
HSPEC = {
    'H1': ('covered_site', sp.TREATED, 'pooled', 'treat_post'),
    'H2a': ('covered_site', sp.TREATED, 'amazon', 'treat_post_x_amazon'),
    'H2b': ('covered_site', sp.TREATED, 'industry', 'treat_post_x_warehousing'),
    'H4a': ('small_uncovered', sp.TREATED, 'pooled', 'treat_post'),
    'H4b': ('courier', ['CA', 'OR', 'WA'], 'pooled', 'treat_post'),
}


def load(roles=('treated', 'comparison')):
    a = pd.read_parquet(ROOT / 'data' / 'analysis.parquet')
    a = a[a['role'].isin(roles) & a['year'].between(2018, 2025)].copy()
    a['dart_rate100'] = 200000 * a['dart_cases'] / a['hours']
    a['one'] = 1.0
    return a


def sub(a, h):
    flag, stacks, _, _ = HSPEC[h]
    return a[a[flag] & a['stack'].isin(stacks)]


def fit_pair(P, tr, keep, kind, se=True):
    """Baseline PPML and PPML with site trends, both on the sites that can carry a trend."""
    ks = pp.trend_sample(P, keep)
    w = sp.wing(P.stack_codes, tr, ks, len(P.stacks))
    D, names = sp.design(P, tr & ks, kind)
    D, names = sp.drop_empty(D, names, P, ks)
    if not names:
        return None, None
    r0 = pp.fit(P, D, names, w=w, keep=ks, se=se) if se else None
    r1 = pp.fit_trend(P, D, names, w=w, keep=ks, se=se)
    if r0 is not None:
        r0['n_treated_units'] = int((tr & ks).sum())
    r1['n_treated_units'] = int((tr & r1['keep']).sum())
    return r0, r1


def ols_trend(P, y, D, names, w, keep):
    """Weighted least squares with a fixed effect and a linear trend for every site, year-by-stack effects
    with the first and last year of every stack as base years, standard errors clustered by state."""
    S, T = len(P.stacks), len(P.years)
    sc = P.stack_codes
    tau = (P.years - P.years.mean()).astype(float)
    cols = [D[j] for j in range(D.shape[0])]
    for s in range(S):
        for t in range(1, T - 1):
            z = np.zeros(P.obs.shape)
            z[sc == s, t] = 1.0
            cols.append(z)
    X = np.stack(cols)
    o = P.obs & keep[:, None]
    u = o.sum(1) >= 3
    o = o & u[:, None]
    n = np.maximum(o.sum(1), 1)
    mt = (o * tau).sum(1) / n
    dt = np.where(o, tau[None, :] - mt[:, None], 0.0)
    stt = np.maximum((dt ** 2).sum(1), 1e-12)

    def detrend(a):
        m = (a * o).sum(-1) / n
        b = (dt * (a - m[..., None]) * o).sum(-1) / stt
        return np.where(o, a - m[..., None] - b[..., None] * dt, 0.0)

    Xd, yd = detrend(X), detrend(y)
    ww = w[:, None] * o
    A = np.einsum('put,qut,ut->pq', Xd, Xd, ww)
    bb = np.einsum('put,ut,ut->p', Xd, yd, ww)
    dg = np.diag(A)
    ok = dg > 1e-10 * dg.max()
    Ai = np.linalg.pinv(A[np.ix_(ok, ok)])
    beta = np.zeros(len(bb))
    beta[ok] = Ai @ bb[ok]
    e = yd - np.tensordot(beta, Xd, axes=1)
    su = np.einsum('put,ut->up', Xd, ww * e)
    cl = P.cluster_codes
    Sg = np.zeros((cl.max() + 1, len(beta)))
    np.add.at(Sg, cl[u], su[u])
    G = len(np.unique(cl[u]))
    V = Ai @ (Sg[:, ok].T @ Sg[:, ok]) @ Ai * G / (G - 1)
    K = D.shape[0]
    return {'names': names, 'coef': beta[:K], 'se': np.sqrt(np.diag(V)[:K]), 'n_units': int(u.sum()),
            'n_obs': int(o.sum()), 'n_clusters': G}


def rows_of(r, model, h, stacks, base_rate=None):
    out = []
    for j, nm in enumerate(r['names']):
        b, s = r['coef'][j], r['se'][j]
        if base_rate is None:
            pc, lo, hi = sp.pct(b), sp.pct(b - 1.96 * s), sp.pct(b + 1.96 * s)
        else:
            pc, lo, hi = 100 * b / base_rate, 100 * (b - 1.96 * s) / base_rate, 100 * (b + 1.96 * s) / base_rate
        out.append({'model': model, 'hypothesis': h, 'stacks': stacks, 'term': nm, 'coef': b, 'se': s, 'pct': pc,
                    'pct_lo': lo, 'pct_hi': hi, 'p_cluster': 2 * stats.norm.sf(abs(b / s)),
                    'n_units': r['n_units'], 'n_obs': r['n_obs'], 'n_treated_units': r.get('n_treated_units'),
                    'n_clusters': r['n_clusters'], 'converged': r.get('converged', True),
                    'treated_pre_mean_rate': base_rate})
    return out


def run_estimates():
    a = load()
    res = []
    t0 = time.time()
    for h, (flag, stacks, kind, term) in HSPEC.items():
        d = sub(a, h)
        P = pp.Panel(d, 'dart_cases')
        tr = P.units['treated'].values.astype(bool)
        keep = np.ones(len(tr), bool)
        r0, r1 = fit_pair(P, tr, keep, kind)
        res += rows_of(r0, 'ppml_same_sites', h, 'all') + rows_of(r1, 'ppml_site_trend', h, 'all')
        print(h, 'ppml %.0fs' % (time.time() - t0), 'baseline %.2f trend %.2f' % (
            sp.pct(r0['coef'][r0['names'].index(term)]), sp.pct(r1['coef'][r1['names'].index(term)])), flush=True)
        if h == 'H1':
            for s in stacks:
                k = P.units['stack'].values == s
                q0, q1 = fit_pair(P, tr & k, k, kind)
                res += rows_of(q0, 'ppml_same_sites', h, s) + rows_of(q1, 'ppml_site_trend', h, s)
        # least squares of the DART rate, with and without site trends, sites with three or more years
        Q = pp.Panel(d, 'one')
        trq = Q.units['treated'].values.astype(bool)
        keepq = Q.obs.sum(1) >= 3
        w = sp.wing(Q.stack_codes, trq, keepq, len(Q.stacks))
        D, names = sp.design(Q, trq, kind)
        D, names = sp.drop_empty(D, names, Q, keepq)
        y = Q.year_array(d['dart_rate100'])
        et, _, _ = sp.time_arrays(Q)
        pre = Q.obs & keepq[:, None] & trq[:, None] & (et < 0)
        base_rate = float(y[pre].mean())
        for fn, model in [(sp.ols_fe, 'ols_rate_same_sites'), (ols_trend, 'ols_rate_site_trend')]:
            r = fn(Q, y, D, names, w, keepq)
            r['n_treated_units'] = int((trq & keepq).sum())
            res += rows_of(r, model, h, 'all', base_rate)
        print(h, 'done %.0fs' % (time.time() - t0), flush=True)
    out = pd.DataFrame(res)
    out.to_csv(OUT / 'site_trends.csv', index=False)
    show = out[out['term'].isin([v[3] for v in HSPEC.values()])]
    print(show[['model', 'hypothesis', 'stacks', 'term', 'pct', 'pct_lo', 'pct_hi', 'p_cluster', 'n_units',
                'n_treated_units']].to_string(index=False))


# ------------------------------------------------------------------------------------------------ RI
_G = {}


def _init():
    a = load(['comparison'])
    _G['P'] = {h: pp.Panel(sub(a, h), 'dart_cases') for h in HSPEC}


def draw(assign):
    amap = dict(zip(sp.TREATED, assign))
    row = {'draw_states': '|'.join(assign)}
    for h, P in _G['P'].items():
        st = P.units['state_ref'].values
        stk = P.units['stack'].values
        tr = np.array([amap[k] == s for k, s in zip(stk, st)])
        keep = ~np.isin(st, list(assign)) | tr
        try:
            _, r1 = fit_pair(P, tr, keep, HSPEC[h][2], se=False)
        except np.linalg.LinAlgError:
            r1 = None
        term = HSPEC[h][3]
        row[h] = r1['coef'][r1['names'].index(term)] if r1 is not None and term in r1['names'] else np.nan
    return row


def chunk(args):
    i0, A = args
    path = DRAWS / ('chunk_%05d.csv' % i0)
    if path.exists():
        return i0, 0
    rows = []
    for j, assign in enumerate(A):
        r = draw(assign)
        r['draw'] = i0 + j
        rows.append(r)
    pd.DataFrame(rows).to_csv(path, index=False)
    return i0, len(rows)


def run_ri(n, size=10, procs=8):
    import multiprocessing as mp
    DRAWS.mkdir(exist_ok=True)
    A = pd.read_csv(ROOT / 'output' / 'inference' / 'ri_assignments.csv', index_col='draw')[sp.TREATED].values[:n]
    tasks = [(i, A[i:i + size]) for i in range(0, n, size)]
    _init()
    t0 = time.time()
    done = 0
    with mp.get_context('fork').Pool(procs) as pool:
        for i0, k in pool.imap_unordered(chunk, tasks):
            done += k
            print('chunk %d, %d draws in %.0f s' % (i0, done, time.time() - t0), flush=True)


def run_summary(n=999):
    est = pd.read_csv(OUT / 'site_trends.csv')
    R = pd.concat([pd.read_csv(f) for f in sorted(DRAWS.glob('chunk_*.csv'))], ignore_index=True)
    R = R[R['draw'] < n]
    assert len(R) == n and R['draw'].nunique() == n, 'draws 0 to n-1 are not all present'
    rows = []
    for h, (_, _, _, term) in HSPEC.items():
        for model in ['ppml_same_sites', 'ppml_site_trend']:
            e = est[(est['model'] == model) & (est['hypothesis'] == h) & (est['stacks'] == 'all')
                    & (est['term'] == term)].iloc[0]
            row = {'hypothesis': h, 'model': model, 'coef': e['coef'], 'pct': e['pct'], 'pct_lo': e['pct_lo'],
                   'pct_hi': e['pct_hi'], 'p_cluster': e['p_cluster'], 'n_units': e['n_units'],
                   'n_treated_units': e['n_treated_units']}
            if model == 'ppml_site_trend':
                v = R[h].dropna().values
                row.update({'p_ri': (1 + np.sum(np.abs(v) >= abs(e['coef']))) / (len(v) + 1), 'ri_draws': len(v),
                            'ri_sd': v.std()})
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / 'site_trends_summary.csv', index=False)
    print(out.to_string(index=False))


if __name__ == '__main__':
    stage = sys.argv[1]
    if stage == 'estimates':
        run_estimates()
    elif stage == 'ri':
        run_ri(int(sys.argv[2]) if len(sys.argv) > 2 else 1999)
    elif stage == 'summary':
        run_summary(int(sys.argv[2]) if len(sys.argv) > 2 else 999)
    elif stage == 'time':
        _init()
        A = pd.read_csv(ROOT / 'output' / 'inference' / 'ri_assignments.csv', index_col='draw')[sp.TREATED].values
        t0 = time.time()
        print(draw(A[0]), '%.1f s' % (time.time() - t0))
