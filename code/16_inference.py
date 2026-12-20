"""Inference built for five treated states.

Stages (first argument):
  placebo   one placebo fit for every comparison state in every stack, the input to Conley and Taber (2011)
            and Ferman and Pinto (2019), plus the per-stack information of the actual pooled fits
  ri        randomisation inference, every law assigned to a random distinct comparison state 9,999 times,
            real treated and later-acting states excluded, Wing weights recomputed in every draw
  wild      wild cluster score bootstrap (Kline and Santos, 2012), 9,999 Rademacher draws
  summary   p-values, Holm adjustment, change at 80% power, joint lead tests and Rambachan and Roth bounds

Outputs go to output/inference.
"""
import os
for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(v, '1')
import pathlib
import sys
import time
import numpy as np
import pandas as pd
from scipy import stats, optimize

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ppml_panel as pp  # noqa: E402
import specs as sp  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / 'output' / 'inference'
OUT.mkdir(parents=True, exist_ok=True)
N_DRAWS = 9999
SEED = 20261219

ALL5 = sp.TREATED
# Every test statistic. outcomes with two entries give the difference first minus second.
HYP = {
    'H1':       dict(flag='covered_site', stacks=ALL5, outcomes=['dart_cases'], kind='pooled', term='treat_post'),
    'H2a':      dict(flag='covered_site', stacks=ALL5, outcomes=['dart_cases'], kind='amazon',
                     term='treat_post_x_amazon'),
    'H2b':      dict(flag='covered_site', stacks=ALL5, outcomes=['dart_cases'], kind='industry',
                     term='treat_post_x_warehousing'),
    'H3b':      dict(flag='covered_site', stacks=['CA', 'MN'], outcomes=['djtr_other_cases', 'total_dafw_cases'],
                     kind='pooled', term='treat_post'),
    'H3b_days': dict(flag='covered_site', stacks=['CA', 'MN'], outcomes=['dafw_days_cap'], kind='pooled',
                     term='treat_post', exposure='total_dafw_cases'),
    'H4a':      dict(flag='small_uncovered', stacks=ALL5, outcomes=['dart_cases'], kind='pooled', term='treat_post'),
    'H4b':      dict(flag='courier', stacks=['CA', 'OR', 'WA'], outcomes=['dart_cases'], kind='pooled',
                     term='treat_post'),
    'H1_event': dict(flag='covered_site', stacks=ALL5, outcomes=['dart_cases'], kind='event', term=None),
}
HOLM = ['H1', 'H2a', 'H2b', 'H3a', 'H3b', 'H4a', 'H4b']


def load(roles):
    a = pd.read_parquet(ROOT / 'data' / 'analysis.parquet')
    return a[a['role'].isin(roles) & a['year'].between(2018, 2025)]


def panels(a, roles_note=''):
    """One panel per hypothesis and outcome, built once."""
    out = {}
    for h, s in HYP.items():
        d = a[a[s['flag']] & a['stack'].isin(s['stacks'])]
        out[h] = [pp.Panel(d, y, exposure=s.get('exposure', 'hours')) for y in s['outcomes']]
    return out


def fit_one(P, tr, keep, kind, se=False, theta0=None):
    w = sp.wing(P.stack_codes, tr, keep, len(P.stacks))
    D, names = sp.design(P, tr & keep, kind)
    D, names = sp.drop_empty(D, names, P, keep)
    if len(names) == 0:
        return None
    return pp.fit(P, D, names, w=w, keep=keep, se=se, theta0=theta0)


def stat_of(h, fits):
    s = HYP[h]
    if any(f is None for f in fits):
        return {}
    if s['kind'] == 'event':
        return {'%s_%s' % (h, n): b for n, b in zip(fits[0]['names'], fits[0]['coef'])}
    vals = []
    for f in fits:
        if s['term'] not in f['names']:
            return {}
        vals.append(f['coef'][f['names'].index(s['term'])])
    return {h: vals[0] - vals[1] if len(vals) == 2 else vals[0]}


# ----------------------------------------------------------------------------------------------- RI
_G = {}


def _init_ri():
    a = load(['comparison'])
    _G['P'] = panels(a)
    _G['states'] = np.array(sorted(a['state'].unique()))


def assignments(states, n, seed=SEED):
    rng = np.random.default_rng(seed)
    return np.array([rng.choice(states, size=len(ALL5), replace=False) for _ in range(n)])


def ri_draw(assign):
    """Placebo statistics for one assignment of the five laws (order of sp.TREATED) to comparison states."""
    amap = dict(zip(ALL5, assign))
    placebo = set(assign)
    row = {'draw_states': '|'.join(assign)}
    for h, Ps in _G['P'].items():
        P0 = Ps[0]
        st = P0.units['state_ref'].values
        stk = P0.units['stack'].values
        tr = np.array([amap[k] == s for k, s in zip(stk, st)])
        keep = ~np.isin(st, list(placebo)) | tr
        fits = [fit_one(P, tr, keep, HYP[h]['kind']) for P in Ps]
        row.update(stat_of(h, fits))
    return row


def ri_chunk(args):
    i0, A = args
    path = OUT / 'ri_draws' / ('chunk_%05d.csv' % i0)
    if path.exists():
        return i0, 0
    rows = []
    for j, assign in enumerate(A):
        r = ri_draw(assign)
        r['draw'] = i0 + j
        rows.append(r)
    pd.DataFrame(rows).to_csv(path, index=False)
    return i0, len(rows)


def run_ri(n_draws=N_DRAWS, chunk=25, procs=8):
    import multiprocessing as mp
    (OUT / 'ri_draws').mkdir(exist_ok=True)
    a = load(['comparison'])
    states = np.array(sorted(a['state'].unique()))
    A = assignments(states, n_draws)
    pd.DataFrame(A, columns=ALL5).to_csv(OUT / 'ri_assignments.csv', index_label='draw')
    tasks = [(i, A[i:i + chunk]) for i in range(0, n_draws, chunk)]
    t0 = time.time()
    ctx = mp.get_context('fork')
    _init_ri()
    done = 0
    with ctx.Pool(procs) as pool:
        for i0, n in pool.imap_unordered(ri_chunk, tasks):
            done += n
            el = time.time() - t0
            print('chunk %d done, %d draws in %.0f s' % (i0, done, el), flush=True)


# ------------------------------------------------------------------------------------- placebo by state
def run_placebo():
    """Single-stack placebo fits for every comparison state, and per-stack information of actual fits."""
    a_c = load(['comparison'])
    a_t = load(['treated', 'comparison'])
    rows, info = [], []
    for h, s in HYP.items():
        if s['kind'] == 'event':
            continue
        for stack in s['stacks']:
            dc = a_c[a_c[s['flag']] & (a_c['stack'] == stack)]
            Ps = [pp.Panel(dc, y, exposure=s.get('exposure', 'hours')) for y in s['outcomes']]
            st = Ps[0].units['state_ref'].values
            for j in np.unique(st):
                tr = st == j
                keep = np.ones(len(tr), bool)
                fits = [fit_one(P, tr, keep, s['kind']) for P in Ps]
                n_tr = int((tr & Ps[0].keep).sum())
                for o, f in zip(s['outcomes'], fits):
                    if f is None:
                        continue
                    for nm, b in zip(f['names'], f['coef']):
                        rows.append({'hypothesis': h, 'stack': stack, 'state': j, 'outcome': o, 'term': nm,
                                     'coef': b, 'n_treated_units': n_tr})
        # actual pooled fit and its information by stack, at the pooled estimate
        dt = a_t[a_t[s['flag']] & a_t['stack'].isin(s['stacks'])]
        for o in s['outcomes']:
            P = pp.Panel(dt, o, exposure=s.get('exposure', 'hours'))
            tr = P.units['treated'].values.astype(bool)
            keep = np.ones(len(tr), bool)
            w = sp.wing(P.stack_codes, tr, keep, len(P.stacks))
            D, names = sp.design(P, tr, s['kind'])
            D, names = sp.drop_empty(D, names, P, keep)
            f = pp.fit(P, D, names, w=w, keep=keep)
            L, K = f['L'], len(names)
            T1 = len(P.years) - 1
            present = np.unique(P.stack_codes[P.keep])
            for si, sc_ in enumerate(present):
                m = P.stack_codes == sc_
                th = np.concatenate([f['theta'][si * T1:(si + 1) * T1], f['coef']])
                g = pp.fit(P, D, names, w=w, keep=m, theta0=th, maxit=0)
                H = g['H']
                Hll, Hlb, Hbb = H[:T1, :T1], H[:T1, T1:], H[T1:, T1:]
                I = -(Hbb - Hlb.T @ np.linalg.solve(Hll, Hlb))
                n_tr = int((tr & m & P.keep).sum())
                for a_ in range(K):
                    for b_ in range(K):
                        info.append({'hypothesis': h, 'outcome': o, 'stack': P.stacks[sc_], 'row': names[a_],
                                     'col': names[b_], 'info': I[a_, b_], 'n_treated_units': n_tr})
            for nm, b, se in zip(names, f['coef'], f['se']):
                info.append({'hypothesis': h, 'outcome': o, 'stack': 'pooled', 'row': nm, 'col': 'coef',
                             'info': b, 'se': se})
        print('placebo done', h, flush=True)
    pd.DataFrame(rows).to_csv(OUT / 'placebo_by_state.csv', index=False)
    pd.DataFrame(info).to_csv(OUT / 'stack_information.csv', index=False)


# ---------------------------------------------------------------------------------------- wild bootstrap
def run_wild(B=N_DRAWS, seed=SEED):
    """Wild cluster score bootstrap with the null imposed, Rademacher weights by state."""
    a_t = load(['treated', 'comparison'])
    rng = np.random.default_rng(seed)
    rows = []
    for h, s in HYP.items():
        if s['kind'] == 'event' or len(s['outcomes']) > 1:
            continue
        dt = a_t[a_t[s['flag']] & a_t['stack'].isin(s['stacks'])]
        P = pp.Panel(dt, s['outcomes'][0], exposure=s.get('exposure', 'hours'))
        tr = P.units['treated'].values.astype(bool)
        keep = np.ones(len(tr), bool)
        w = sp.wing(P.stack_codes, tr, keep, len(P.stacks))
        D, names = sp.design(P, tr, s['kind'])
        D, names = sp.drop_empty(D, names, P, keep)
        j = names.index(s['term'])
        others = [k for k in range(len(names)) if k != j]
        r = pp.fit(P, D[others], [names[k] for k in others], w=w, keep=keep, se=False)
        L = len(r['theta']) - len(others)
        th = np.zeros(L + len(names))
        th[:L] = r['theta'][:L]
        th[L + np.array(others, int)] = r['coef']
        g = pp.fit(P, D, names, w=w, keep=keep, theta0=th, maxit=0)
        H, Sg = g['H'], g['Sg'][g['cluster_index']]
        jj = L + j
        oo = [k for k in range(H.shape[0]) if k != jj]
        a_ = np.linalg.solve(H[np.ix_(oo, oo)], H[oo, jj])
        s_g = Sg[:, jj] - Sg[:, oo] @ a_
        t0 = s_g.sum() / np.sqrt((s_g ** 2).sum())
        V = rng.choice([-1.0, 1.0], size=(B, len(s_g)))
        tb = (V @ s_g) / np.sqrt((s_g ** 2).sum())
        p = (1 + np.sum(np.abs(tb) >= abs(t0))) / (B + 1)
        rows.append({'hypothesis': h, 'term': s['term'], 'score_t': t0, 'p_wild_score': p, 'B': B,
                     'n_clusters': len(s_g)})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / 'wild_score_bootstrap.csv', index=False)


# ------------------------------------------------------------------------------------------------ summary
def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def actual_estimates():
    m = pd.read_csv(ROOT / 'output' / 'estimates' / 'main_estimates.csv')
    m = m[m['stacks'].isin(['all', 'CA+MN'])]
    pick = lambda h, smp, o, spec, t: m[(m['hypothesis'] == h) & (m['sample'] == smp) & (m['outcome'] == o)  # noqa
                                        & (m['spec'] == spec) & (m['term'] == t)].iloc[0]
    out = {
        'H1': pick('H1', 'covered', 'dart_cases', 'pooled', 'treat_post'),
        'H2a': pick('H2a', 'covered', 'dart_cases', 'amazon', 'treat_post_x_amazon'),
        'H2b': pick('H2b', 'covered', 'dart_cases', 'industry', 'treat_post_x_warehousing'),
        'H4a': pick('H4a', 'small_uncovered', 'dart_cases', 'pooled', 'treat_post'),
        'H4b': pick('H4b', 'courier', 'dart_cases', 'pooled', 'treat_post'),
        'H3b_days': pick('H3b_days', 'covered_ca_mn', 'dafw_days_cap_per_case', 'pooled', 'treat_post'),
    }
    out = {k: (float(v['coef']), float(v['se']), float(v['p_cluster'])) for k, v in out.items()}
    j = pd.read_csv(ROOT / 'output' / 'estimates' / 'case_type_joint.csv')
    r = j[j['contrast'] == 'djtr_other_cases minus total_dafw_cases'].iloc[0]
    out['H3b'] = (float(r['diff']), float(r['se']), float(r['p_cluster']))
    return out


def combine_placebos(h, n_comb=99999, seed=SEED, fp=False):
    """Conley and Taber (2011) distribution of the pooled estimate under the null, optionally with the
    Ferman and Pinto (2019) rescaling of every placebo estimate to the treated group size."""
    s = HYP[h]
    pl = pd.read_csv(OUT / 'placebo_by_state.csv')
    inf = pd.read_csv(OUT / 'stack_information.csv')
    rng = np.random.default_rng(seed)
    comb = []
    idx = None
    for o in s['outcomes']:
        I_all = inf[(inf['hypothesis'] == h) & (inf['outcome'] == o) & (inf['stack'] != 'pooled')]
        names = list(dict.fromkeys(I_all['row']))
        K = len(names)
        Isum = np.zeros((K, K))
        parts = []
        for stack in s['stacks']:
            Id = I_all[I_all['stack'] == stack].pivot(index='row', columns='col', values='info')
            Id = Id.reindex(index=names, columns=names).fillna(0).values
            need = [names[k] for k in range(K) if Id[k, k] > 1e-12]
            n_tr = I_all.loc[I_all['stack'] == stack, 'n_treated_units'].iloc[0]
            q = pl[(pl['hypothesis'] == h) & (pl['outcome'] == o) & (pl['stack'] == stack)]
            E = q.pivot_table(index='state', columns='term', values='coef')
            N = q.groupby('state')['n_treated_units'].first()
            E = E.dropna(subset=need)
            E = E.reindex(columns=names).fillna(0.0)
            N = N.loc[E.index].values.astype(float)
            Ev = E.values.copy()
            if fp:
                for k in range(K):
                    if names[k] not in need:
                        continue
                    X = np.column_stack([np.ones(len(N)), 1.0 / N])
                    coefs, _ = optimize.nnls(X, Ev[:, k] ** 2)
                    A_, B_ = coefs
                    den = A_ + B_ / N
                    num = A_ + B_ / n_tr
                    with np.errstate(divide='ignore', invalid='ignore'):
                        Ev[:, k] *= np.sqrt(np.where(den > 0, num / den, 1.0))
            Isum += Id
            parts.append((Id, Ev, E.index.values))
        if idx is None:
            idx = [rng.integers(0, len(p[1]), n_comb) for p in parts]
        Iinv = np.linalg.pinv(Isum)
        tot = np.zeros((n_comb, K))
        for (Id, Ev, _), ix in zip(parts, idx):
            tot += Ev[ix] @ Id.T
        e = tot @ Iinv.T
        comb.append(e[:, names.index(s['term'])])
    return comb[0] - comb[1] if len(comb) == 2 else comb[0]


def info_check():
    """Matrix-weighted sum of stack estimates against the pooled estimate, actual data."""
    inf = pd.read_csv(OUT / 'stack_information.csv')
    m = pd.read_csv(ROOT / 'output' / 'estimates' / 'main_estimates.csv')
    rows = []
    for h in ['H1', 'H4a', 'H4b']:
        s = HYP[h]
        o = s['outcomes'][0]
        I_all = inf[(inf['hypothesis'] == h) & (inf['outcome'] == o) & (inf['stack'] != 'pooled')]
        names = list(dict.fromkeys(I_all['row']))
        smp = {'H1': 'covered', 'H4a': 'small_uncovered', 'H4b': 'courier'}[h]
        Isum, tot = 0, 0
        for stack in s['stacks']:
            Id = I_all[I_all['stack'] == stack].pivot(index='row', columns='col', values='info')
            Id = Id.reindex(index=names, columns=names).fillna(0).values
            b = m[(m['sample'] == smp) & (m['outcome'] == o) & (m['spec'] == 'pooled') & (m['stacks'] == stack)]
            bv = np.array([b.loc[b['term'] == n, 'coef'].iloc[0] if (b['term'] == n).any() else 0.0
                           for n in names])
            Isum = Isum + Id
            tot = tot + Id @ bv
        comb = np.linalg.pinv(Isum) @ tot
        pooled = inf[(inf['hypothesis'] == h) & (inf['stack'] == 'pooled') & (inf['row'] == 'treat_post')]
        rows.append({'hypothesis': h, 'weighted_stack_sum': comb[names.index('treat_post')],
                     'pooled': float(pooled['info'].iloc[0])})
    return pd.DataFrame(rows)


def ri_table():
    files = sorted((OUT / 'ri_draws').glob('chunk_*.csv'))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True).sort_values('draw')


def two_sided(draws, obs):
    v = np.asarray(draws, float)
    v = v[~np.isnan(v)]
    return (1 + np.sum(np.abs(v) >= abs(obs))) / (len(v) + 1), len(v)


def event_cluster_fit():
    a = load(['treated', 'comparison'])
    d = a[a['covered_site']]
    P = pp.Panel(d, 'dart_cases')
    tr = P.units['treated'].values.astype(bool)
    keep = np.ones(len(tr), bool)
    w = sp.wing(P.stack_codes, tr, keep, len(P.stacks))
    D, names = sp.design(P, tr, 'event')
    D, names = sp.drop_empty(D, names, P, keep)
    return pp.fit(P, D, names, w=w, keep=keep)


def rr_bounds(beta, V, names, Mbar=(0, 0.5, 1, 1.5, 2), n_sim=99999, seed=SEED):
    """Relative-magnitude bounds (Rambachan and Roth, 2023) for the mean of the event coefficients 0 to 3.
    The worst-case bias of the mean of post coefficients k = 0..3 is 2.5 Mbar m, where m is the largest
    change between adjacent pre-law coefficients (event_-1 fixed at zero). The interval is the 2.5th
    percentile of simulated lower bounds and the 97.5th percentile of simulated upper bounds."""
    ks = np.array([int(n.split('_')[1]) for n in names])
    pre_k = sorted(k for k in ks if k < -1)
    post_k = [k for k in ks if 0 <= k <= 3]

    def stats_of(b):
        full = dict(zip(ks, b))
        full[-1] = 0.0
        seq = [full[k] for k in pre_k] + [0.0]
        m_ = np.max(np.abs(np.diff(seq)))
        th = np.mean([full[k] for k in post_k])
        return th, m_

    th, m_ = stats_of(beta)
    rng = np.random.default_rng(seed)
    sims = rng.multivariate_normal(beta, V, size=n_sim)
    S = np.array([stats_of(b) for b in sims])
    rows = []
    for M in Mbar:
        lo, hi = S[:, 0] - 2.5 * M * S[:, 1], S[:, 0] + 2.5 * M * S[:, 1]
        rows.append({'Mbar': M, 'theta': th, 'm_pre_max_change': m_, 'bound_lo': th - 2.5 * M * m_,
                     'bound_hi': th + 2.5 * M * m_, 'ci_lo': np.percentile(lo, 2.5),
                     'ci_hi': np.percentile(hi, 97.5)})
    return pd.DataFrame(rows)


def run_summary():
    R = ri_table()
    act = actual_estimates()
    rows = []
    for h in ['H1', 'H2a', 'H2b', 'H3b', 'H4a', 'H4b', 'H3b_days']:
        b, se, pc = act[h]
        p_ri, nd = two_sided(R[h], b)
        sd = np.nanstd(R[h].values)
        ct = combine_placebos(h)
        fpv = combine_placebos(h, fp=True)
        rows.append({'hypothesis': h, 'coef': b, 'pct': sp.pct(b), 'se_cluster': se, 'p_cluster': pc,
                     'p_ri': p_ri, 'ri_draws': nd, 'ri_sd': sd,
                     'fall_80_power_pct': -sp.pct(-2.8 * sd), 'rise_80_power_pct': sp.pct(2.8 * sd),
                     'p_conley_taber': two_sided(ct, b)[0], 'p_ferman_pinto': two_sided(fpv, b)[0],
                     'ct_ci_lo_pct': sp.pct(b - np.percentile(ct, 97.5)),
                     'ct_ci_hi_pct': sp.pct(b - np.percentile(ct, 2.5))})
    # H3a from 15_bunching.py
    be = pd.read_csv(ROOT / 'output' / 'bunching' / 'bunching_estimates.csv')
    b3 = float(be[(be['spec'] == 'baseline') & (be['group'] == 'DiD_vs_comparison_states')]['change'].iloc[0])
    br = pd.read_csv(ROOT / 'output' / 'bunching' / 'bunching_ri.csv')
    bs = pd.read_csv(ROOT / 'output' / 'bunching' / 'bunching_bootstrap.csv')
    p3, n3 = two_sided(br['DiD_vs_comparison_states'], b3)
    se3 = bs['DiD_vs_comparison_states'].std()
    rows.append({'hypothesis': 'H3a', 'coef': b3, 'pct': np.nan, 'se_cluster': se3,
                 'p_cluster': 2 * stats.norm.sf(abs(b3 / se3)), 'p_ri': p3, 'ri_draws': n3,
                 'ri_sd': br['DiD_vs_comparison_states'].std(),
                 'rise_80_power_pct': 2.8 * br['DiD_vs_comparison_states'].std()})
    T = pd.DataFrame(rows)
    hm = T['hypothesis'].isin(HOLM)
    T.loc[hm, 'p_holm'] = holm(T.loc[hm, 'p_ri'].values)
    wild = OUT / 'wild_score_bootstrap.csv'
    if wild.exists():
        T = T.merge(pd.read_csv(wild)[['hypothesis', 'p_wild_score']], on='hypothesis', how='left')
    T.to_csv(OUT / 'inference_summary.csv', index=False)
    print(T.round(4).to_string(index=False))
    print(info_check().round(5).to_string(index=False))

    # joint lead tests and relative-magnitude bounds, H1 event study
    f = event_cluster_fit()
    names = f['names']
    ev_cols = ['H1_event_' + n for n in names]
    E = R[ev_cols].dropna().values
    Vri = np.cov(E, rowvar=False)
    leads = [i for i, n in enumerate(names) if int(n.split('_')[1]) < -1]
    bl = f['coef'][leads]
    W_cl = bl @ np.linalg.solve(f['V'][np.ix_(leads, leads)], bl)
    Vl = Vri[np.ix_(leads, leads)]
    W_ri = bl @ np.linalg.solve(Vl, bl)
    W_draws = np.einsum('ij,ij->i', E[:, leads], np.linalg.solve(Vl, E[:, leads].T).T)
    lead = pd.DataFrame([{'test': 'joint_leads_cluster_wald', 'stat': W_cl, 'df': len(leads),
                          'p': stats.chi2.sf(W_cl, len(leads))},
                         {'test': 'joint_leads_randomisation_wald', 'stat': W_ri, 'df': len(leads),
                          'p': (1 + np.sum(W_draws >= W_ri)) / (len(W_draws) + 1)}])
    lead.to_csv(OUT / 'joint_lead_tests.csv', index=False)
    print(lead.round(4).to_string(index=False))
    pd.DataFrame({'term': names, 'coef': f['coef'], 'se_cluster': f['se'],
                  'se_ri': np.sqrt(np.diag(Vri))}).to_csv(OUT / 'event_study_h1.csv', index=False)
    rr = pd.concat([rr_bounds(f['coef'], Vri, names).assign(covariance='randomisation'),
                    rr_bounds(f['coef'], f['V'], names).assign(covariance='cluster')])
    for c in ['theta', 'bound_lo', 'bound_hi', 'ci_lo', 'ci_hi']:
        rr[c + '_pct'] = sp.pct(rr[c])
    rr.to_csv(OUT / 'rambachan_roth.csv', index=False)
    print(rr[['covariance', 'Mbar', 'theta_pct', 'bound_lo_pct', 'bound_hi_pct', 'ci_lo_pct', 'ci_hi_pct']]
          .round(2).to_string(index=False))


if __name__ == '__main__':
    stage = sys.argv[1]
    if stage == 'placebo':
        run_placebo()
    elif stage == 'ri':
        n = int(sys.argv[2]) if len(sys.argv) > 2 else N_DRAWS
        run_ri(n)
    elif stage == 'wild':
        run_wild()
    elif stage == 'summary':
        run_summary()
    elif stage == 'time':
        _init_ri()
        A = assignments(_G['states'], 3, seed=1)
        for x in A:
            t = time.time()
            r = ri_draw(x)
            print('%.1f s' % (time.time() - t), {k: round(v, 4) for k, v in r.items() if not isinstance(v, str)
                                                and not k.startswith('H1_event')})
