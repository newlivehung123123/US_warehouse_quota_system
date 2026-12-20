"""Robustness checks for the stacked PPML estimates (Tables S8, S10 to S18, S22, S24 and S26).

Stages
  checks  S10 placebo law two years before every real law (years before the law only), S11 one treated
          state dropped at a time, S12 comparison states matched on enforcement regime, S13 later-acting
          states (Connecticut, Illinois and Rhode Island) as the comparison group, S14 without 2020 and 2021
          and with the DART rate as outcome, S15 without partial years, S16 window from 2016 to 2025, S18
          placebo industries, S24 statewide rule of 1,000 employees, S26 a fixed effect for Amazon sites in
          every year of every stack, and sites present in every year. Event studies and joint lead tests for
          the checks that change the sample.
  rc      S17 repeated cross-sections, no site links, coverage from employment in the year itself, a fixed
          effect for every state, six-digit NAICS code, size band and Amazon ownership in every stack.
  alt     S8 estimators of Sun and Abraham (2021), Borusyak et al. (2024) and Callaway and Sant'Anna (2021),
          with a bootstrap over states stratified by treated and comparison states.
  types   S22 case types and days per case in New York, Oregon and Washington, which have no trigger.

Writes output/robustness/*.csv.
"""
import os
for _v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']:
    os.environ[_v] = '1'
import importlib.util  # noqa: E402
import multiprocessing as mp  # noqa: E402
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
DATA = ROOT / 'data'
OUT = ROOT / 'output' / 'robustness'
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20261219
B_BOOT = 499
YEARS = np.arange(2018, 2026)

_spec = importlib.util.spec_from_file_location('stacks06', ROOT / 'code' / '06_build_stacks.py')
_m06 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_m06)
LAWS, COMPARISON = _m06.LAWS, _m06.COMPARISON

HSPEC = {
    'H1': ('covered_site', sp.TREATED, 'pooled', 'treat_post'),
    'H2a': ('covered_site', sp.TREATED, 'amazon', 'treat_post_x_amazon'),
    'H2b': ('covered_site', sp.TREATED, 'industry', 'treat_post_x_warehousing'),
    'H4a': ('small_uncovered', sp.TREATED, 'pooled', 'treat_post'),
    'H4b': ('courier', ['CA', 'OR', 'WA'], 'pooled', 'treat_post'),
}
STACK_REGIME = {'CA': 'State Plan', 'MN': 'State Plan', 'OR': 'State Plan', 'WA': 'State Plan',
                'NY': 'federal OSHA'}


def load():
    a = pd.read_parquet(DATA / 'analysis.parquet')
    a['dart_rate100'] = 200000 * a['dart_cases'] / a['hours']
    a['one'] = 1.0
    return a


def base(a, flag, stacks, roles=('treated', 'comparison'), years=(2018, 2025)):
    return a[a[flag] & a['role'].isin(roles) & a['stack'].isin(stacks) & a['year'].between(*years)]


def estimate(d, outcome, kind, exposure='hours', years=YEARS, extra=None, shift=0):
    P = pp.Panel(d, outcome, exposure=exposure, years=years)
    tr = P.units['treated'].values.astype(bool)
    keep = np.ones(len(tr), bool)
    w = sp.wing(P.stack_codes, tr, keep, len(P.stacks))
    D, names = sp.design(P, tr, kind, shift)
    if extra is not None:
        D2, n2 = extra(P)
        D, names = np.concatenate([D, D2]), names + n2
    D, names = sp.drop_empty(D, names, P, keep)
    r = pp.fit(P, D, names, w=w, keep=keep)
    r['n_treated_units'] = int((tr & P.keep).sum())
    return r, P


def rows_of(r, keep_terms=None, **tags):
    out = []
    for j, nm in enumerate(r['names']):
        if keep_terms is not None and nm not in keep_terms:
            continue
        b, s = r['coef'][j], r['se'][j]
        out.append(dict(tags, term=nm, coef=b, se=s, pct=sp.pct(b), pct_lo=sp.pct(b - 1.96 * s),
                        pct_hi=sp.pct(b + 1.96 * s), p_cluster=2 * stats.norm.sf(abs(b / s)),
                        n_units=r['n_units'], n_obs=r['n_obs'], n_treated_units=r.get('n_treated_units'),
                        n_clusters=r['n_clusters'], converged=r['converged']))
    return out


def lead_test(r):
    idx = [j for j, nm in enumerate(r['names']) if nm.startswith('event_') and int(nm[6:]) <= -2]
    b = r['coef'][idx]
    V = r['V'][np.ix_(idx, idx)]
    W = float(b @ np.linalg.solve(V, b))
    return W, len(idx), float(stats.chi2.sf(W, len(idx)))


def amazon_year_fe(P):
    """Amazon ownership in the reference year times every year of every stack (first year the base)."""
    a = P.units['amazon_ref'].values.astype(float)
    D, names = [], []
    for s, st in enumerate(P.stacks):
        for t in range(1, len(P.years)):
            z = np.zeros(P.obs.shape)
            z[(P.stack_codes == s), t] = a[P.stack_codes == s]
            D.append(z)
            names.append(f'amazon_{st}_{P.years[t]}')
    return np.stack(D), names


def regime_map():
    o = pd.read_csv(ROOT / 'output' / 'tables' / 'inspection_office_by_state.csv')
    return dict(zip(o['SITE_STATE'], o['regime']))


def balanced(d, n_years):
    n = d.groupby(['site_id', 'stack'])['year'].transform('nunique')
    return d[n == n_years]


# ----------------------------------------------------------------------------------------------- checks

def run_checks():
    t0 = time.time()
    a = load()
    reg = regime_map()
    res, ev, leads = [], [], []

    def add(r, check, hyp, outcome='dart_cases'):
        res.extend(rows_of(r, check=check, hypothesis=hyp, outcome=outcome))

    for hyp, (flag, stacks, kind, term) in HSPEC.items():
        d0 = base(a, flag, stacks)
        variants = {'baseline': (d0, {}),
                    'matched_regime': (d0[d0['role'].eq('treated') | d0['state_ref'].map(reg).fillna('federal OSHA')
                                          .eq(d0['stack'].map(STACK_REGIME))], {}),
                    'later_acting': (base(a, flag, stacks, roles=('treated', 'later_acting')), {}),
                    'drop_2020_2021': (d0[~d0['year'].isin([2020, 2021])],
                                       {'years': np.array([2018, 2019, 2022, 2023, 2024, 2025])}),
                    'drop_partial': (d0[~d0['partial_year']], {}),
                    'window_2016_2025': (base(a, flag, stacks, years=(2016, 2025)),
                                         {'years': np.arange(2016, 2026)}),
                    'balanced': (balanced(d0, 8), {}),
                    'placebo_law_2yr': (d0[d0['year'] < d0['law_year']], {'shift': 2})}
        if flag == 'covered_site':
            variants['statewide'] = (base(a, 'covered_statewide', stacks), {})
            variants['amazon_year_fe'] = (d0, {'extra': amazon_year_fe})
        for s in stacks:
            variants['drop_' + s] = (d0[d0['stack'].ne(s)], {})
        for name, (d, kw) in variants.items():
            r, _ = estimate(d, 'dart_cases', kind, **kw)
            add(r, name, hyp)
            if kind == 'pooled' and name in ('baseline', 'matched_regime', 'later_acting', 'window_2016_2025',
                                             'balanced', 'statewide'):
                kw2 = {k: v for k, v in kw.items() if k == 'years'}
                re_, _ = estimate(d, 'dart_cases', 'event', **kw2)
                ev.extend(rows_of(re_, check=name, hypothesis=hyp, outcome='dart_cases'))
                W, df, p = lead_test(re_)
                leads.append({'check': name, 'hypothesis': hyp, 'wald': W, 'df': df, 'p_cluster': p})
            print(f'{hyp} {name} {time.time() - t0:.0f}s', flush=True)

        # DART rate per 100 full-time workers as outcome, least squares with the same fixed effects
        P = pp.Panel(d0, 'one')
        tr = P.units['treated'].values.astype(bool)
        keep = np.ones(len(tr), bool)
        w = sp.wing(P.stack_codes, tr, keep, len(P.stacks))
        D, names = sp.design(P, tr, kind)
        D, names = sp.drop_empty(D, names, P, keep)
        y = P.year_array(d0['dart_rate100'])
        r = sp.ols_fe(P, y, D, names, w, keep)
        et, _, _ = sp.time_arrays(P)
        pre = P.obs & tr[:, None] & (et < 0)
        base_rate = float(y[pre].mean())
        for j, nm in enumerate(r['names']):
            b, s = r['coef'][j], r['se'][j]
            res.append({'check': 'dart_rate_ols', 'hypothesis': hyp, 'outcome': 'dart_rate100', 'term': nm,
                        'coef': b, 'se': s, 'pct': 100 * b / base_rate, 'pct_lo': 100 * (b - 1.96 * s) / base_rate,
                        'pct_hi': 100 * (b + 1.96 * s) / base_rate, 'p_cluster': 2 * stats.norm.sf(abs(b / s)),
                        'n_units': r['n_units'], 'n_obs': r['n_obs'], 'n_clusters': r['n_clusters'],
                        'converged': True, 'treated_pre_mean_rate': base_rate})

    # Placebo industries, warehouse codes outside the NAICS list of every law
    for name, d in [('placebo_naics_all_sizes', base(a, 'placebo_naics', sp.TREATED)),
                    ('placebo_naics_100plus', base(a, 'placebo_naics', sp.TREATED).query('employees_ref >= 100')),
                    ('placebo_493120_493190_CA_MN', base(a, 'placebo_naics', ['CA', 'MN'])
                     .query("naics_ref in ['493120', '493190']"))]:
        r, _ = estimate(d, 'dart_cases', 'pooled')
        add(r, name, 'placebo_industry')
        print(name, f'{time.time() - t0:.0f}s', flush=True)

    pd.DataFrame(res).to_csv(OUT / 'checks.csv', index=False)
    pd.DataFrame(ev).to_csv(OUT / 'checks_event_studies.csv', index=False)
    pd.DataFrame(leads).to_csv(OUT / 'checks_lead_tests.csv', index=False)
    show = pd.DataFrame(res)
    show = show[show['term'].isin(['treat_post', 'treat_post_x_amazon', 'treat_post_x_warehousing'])]
    print(show[['hypothesis', 'check', 'term', 'pct', 'se', 'p_cluster', 'n_units', 'n_treated_units']]
          .round(3).to_string(index=False))
    print(pd.DataFrame(leads).round(4).to_string(index=False))


# --------------------------------------------------------------------------------- repeated cross-section

def band(e, thr):
    """Size bands from the threshold of the law, then 250, 500 and 1,000 employees."""
    cuts = [thr] + [c for c in (250, 500, 1000) if c > thr] + [np.inf]
    return pd.cut(e, cuts, right=False, labels=False)


def rc_sample(p, kind):
    """Group-by-year totals for one repeated cross-section sample, with Wing et al. (2024) weights from the
    count of site-years in the reference year."""
    out = []
    for s, law in LAWS.items():
        if kind == 'courier' and s not in ('CA', 'OR', 'WA'):
            continue
        q = p[p['state'].isin(COMPARISON | {s}) & p['year'].between(2018, 2025)]
        if kind == 'courier':
            q = q[q['naics6'].eq('492110')]
        else:
            q = q[law['cover'](q['naics6']) & (q['employees'] >= law['thr'])]
        q = q.assign(stack=s, treated=q['state'].eq(s), band=band(q['employees'], law['thr']))
        ref = q[q['year'] == law['T'] - 1]
        out.append((q, ref['treated'].sum(), (~ref['treated']).sum()))
    nd = np.array([o[1] for o in out], float)
    nc = np.array([o[2] for o in out], float)
    wc = (nd / nd.sum()) / (nc / nc.sum())
    frames = []
    for (q, _, _), w in zip(out, wc):
        q = q.copy()
        q['industry_group'] = np.where(q['naics6'].str.startswith('493') | q['naics6'].eq('454110'),
                                       'warehousing_and_ecommerce',
                                       np.where(q['naics6'].str.startswith(('423', '424')), 'wholesale', 'courier'))
        q['grp'] = q['state'] + '|' + q['naics6'] + '|' + q['band'].astype(str) + '|' + q['amazon'].astype(str)
        g = q.groupby(['stack', 'grp', 'year'], as_index=False).agg(
            dart_cases=('dart_cases', 'sum'), hours=('hours', 'sum'), sites=('site_id', 'size'),
            state_ref=('state', 'first'), treated=('treated', 'first'), amazon_ref=('amazon', 'first'),
            industry_group=('industry_group', 'first'), naics_ref=('naics6', 'first'))
        g['w'] = np.where(g['treated'], 1.0, w)
        frames.append(g)
    g = pd.concat(frames, ignore_index=True)
    g['site_id'] = g['grp']
    g['employees_ref'] = 0.0
    return g


def run_rc():
    p = pd.read_parquet(DATA / 'panel_site_year.parquet')
    p = p[p['clean'] & (p['hours'] > 0)]
    res = []
    for hyp, kind, sample in [('H1', 'pooled', 'covered'), ('H2a', 'amazon', 'covered'),
                              ('H2b', 'industry', 'covered'), ('H4b', 'pooled', 'courier')]:
        g = rc_sample(p, sample)
        P = pp.Panel(g, 'dart_cases', unit_cols=('grp', 'stack'), weight='w')
        tr = P.units['treated'].values.astype(bool)
        D, names = sp.design(P, tr, kind)
        D, names = sp.drop_empty(D, names, P, np.ones(len(tr), bool))
        r = pp.fit(P, D, names, w=P.w)
        r['n_treated_units'] = int((tr & P.keep).sum())
        res.extend(rows_of(r, check='repeated_cross_section', hypothesis=hyp, outcome='dart_cases',
                           n_site_years=int(g['sites'].sum()), n_groups=int(g['grp'].nunique())))
        print(hyp, flush=True)
    out = pd.DataFrame(res)
    out.to_csv(OUT / 'repeated_cross_section.csv', index=False)
    print(out[['hypothesis', 'term', 'pct', 'se', 'p_cluster', 'n_units', 'n_treated_units', 'n_site_years']]
          .round(3).to_string(index=False))


# --------------------------------------------------------------------------------- alternative estimators

G = {}


def boot_multiplicity(cl_treated, n_clusters, rng):
    """Frequency of every state in one bootstrap draw, resampling treated and comparison states apart."""
    m = np.zeros(n_clusters)
    tr_idx = np.flatnonzero(cl_treated)
    co_idx = np.flatnonzero(~cl_treated)
    np.add.at(m, rng.choice(tr_idx, len(tr_idx)), 1)
    np.add.at(m, rng.choice(co_idx, len(co_idx)), 1)
    return m


def imputation(P, tr, wu):
    """Poisson imputation estimator: year-by-stack effects and site effects from untreated site-years,
    counterfactual cases for treated site-years in full years after the law, ratio of cases to
    counterfactual cases."""
    et, post, part = sp.time_arrays(P)
    treated_after = tr[:, None] & ((post > 0) | (part > 0))
    Q = pp.Panel.__new__(pp.Panel)
    Q.__dict__.update(P.__dict__)
    Q.e = np.where(treated_after, 0.0, P.e)
    Q.obs = Q.e > 0
    Q.y = np.where(Q.obs, P.y, 0.0)
    Q.Y = Q.y.sum(1)
    Q.keep = Q.Y > 0
    r = pp.fit(Q, np.zeros((0,) + P.y.shape), [], w=wu, keep=np.ones(len(tr), bool), se=False)
    S, T = len(P.stacks), len(P.years)
    lam = np.zeros((S, T))
    lam[:, 1:] = r['theta'][:S * (T - 1)].reshape(S, T - 1)
    el = P.e * np.exp(lam[P.stack_codes])
    pre = P.obs & tr[:, None] & (et < 0)
    fp = P.obs & tr[:, None] & (post > 0)
    ypre, epre = (P.y * pre).sum(1), (el * pre).sum(1)
    ok = tr & (epre > 0)
    yhat = np.where(ok, ypre / np.where(epre > 0, epre, 1.0), 0.0) * (el * fp).sum(1)
    yobs = (P.y * fp).sum(1)
    return 100 * ((wu * yobs)[ok].sum() / (wu * yhat)[ok].sum() - 1)


def cs_rate(P, tr, wu, hours=False):
    """Callaway and Sant'Anna (2021) estimator on the DART rate per 100 full-time workers, never-treated
    comparison sites of the same stack, base year the reference year of the stack, sites observed in both
    years, unconditional parallel trends. Returns the average over full years after the law in percent of
    the counterfactual treated rate, and ATT(g, t) for every stack and year. With hours=True every site is
    weighted by its hours in the reference year, which brings the estimand closer to the Poisson estimates."""
    rate = np.where(P.obs, 200000 * P.y / np.where(P.obs, P.e, 1.0), np.nan)
    et, post, part = sp.time_arrays(P)
    att, num, cf = [], 0.0, 0.0
    wsum = 0.0
    for s, st in enumerate(P.stacks):
        m = P.stack_codes == s
        b = int(np.flatnonzero(P.years == LAWS[st]['T'] - 1)[0])
        for t in range(len(P.years)):
            if t == b:
                continue
            both = m & P.obs[:, b] & P.obs[:, t] & (wu > 0)
            dr = rate[:, t] - rate[:, b]
            hw = P.e[:, b] if hours else 1.0
            wt, wc = wu * hw * (both & tr), wu * hw * (both & ~tr)
            if wt.sum() == 0 or wc.sum() == 0:
                continue
            a_st = (wt * np.nan_to_num(dr)).sum() / wt.sum() - (wc * np.nan_to_num(dr)).sum() / wc.sum()
            k = int(P.years[t] - LAWS[st]['T'])
            full = k >= (1 if LAWS[st]['partial'] else 0)
            att.append({'stack': st, 'year': int(P.years[t]), 'event_time': k, 'att_rate': a_st,
                        'n_treated': wt.sum(), 'full_post': full})
            if full:
                mean_t = (wt * np.nan_to_num(rate[:, t])).sum() / wt.sum()
                num += wt.sum() * a_st
                cf += wt.sum() * (mean_t - a_st)
                wsum += wt.sum()
    return 100 * num / cf, num / wsum, att


def sun_abraham(P, tr):
    """Interaction-weighted estimator: an event-time coefficient for every stack, aggregated over full years
    after the law with weights equal to treated site-years."""
    et, post, part = sp.time_arrays(P)
    ok = P.obs & P.keep[:, None]
    D, names, wts = [], [], []
    for s, st in enumerate(P.stacks):
        m = (P.stack_codes == s) & tr
        for k in sorted(set(np.unique(et[m & P.keep])) - {-1}):
            z = (m[:, None] & (et == k)).astype(float)
            if not np.any(z * ok):
                continue
            D.append(z)
            names.append(f'{st}_event_{k}')
            full = k >= (1 if LAWS[st]['partial'] else 0)
            wts.append(float((z * ok).sum()) if full else 0.0)
    D = np.stack(D)
    r = pp.fit(P, D, names, w=np.ones(len(tr)), keep=np.ones(len(tr), bool))
    a = np.array(wts) / sum(wts)
    b, s = pp.lincom(r, a)
    return b, s, r


def _boot_one(i):
    P, tr, cl_tr = G['P'], G['tr'], G['cl_tr']
    rng = np.random.default_rng([SEED, G['h_id'], i])
    m = boot_multiplicity(cl_tr, len(P.clusters), rng)
    wu = m[P.cluster_codes]
    return i, imputation(P, tr, wu), cs_rate(P, tr, wu)[0], cs_rate(P, tr, wu, hours=True)[0]


def run_alt():
    t0 = time.time()
    a = load()
    rows, att_rows, boot_rows = [], [], []
    for h_id, (hyp, (flag, stacks, kind, term)) in enumerate([(h, HSPEC[h]) for h in ['H1', 'H4a', 'H4b']]):
        d = base(a, flag, stacks)
        P = pp.Panel(d, 'dart_cases')
        tr = P.units['treated'].values.astype(bool)
        ones = np.ones(len(tr))
        # stacked PPML, effect relative to all years before the law, and relative to the reference year
        r_p, _ = estimate(d, 'dart_cases', 'pooled')
        j = r_p['names'].index('treat_post')
        rows.append({'hypothesis': hyp, 'estimator': 'stacked_ppml_all_pre_years', 'pct': sp.pct(r_p['coef'][j]),
                     'pct_lo': sp.pct(r_p['coef'][j] - 1.96 * r_p['se'][j]),
                     'pct_hi': sp.pct(r_p['coef'][j] + 1.96 * r_p['se'][j]), 'se_type': 'state cluster'})
        r_e, Pe = estimate(d, 'dart_cases', 'event')
        et, post, _ = sp.time_arrays(Pe)
        trp = Pe.units['treated'].values.astype(bool)
        wts = []
        for nm in r_e['names']:
            k = int(nm[6:])
            wts.append(float((Pe.obs & trp[:, None] & (et == k) & (post > 0)).sum()))
        wts = np.array(wts) / sum(wts)
        b, s = pp.lincom(r_e, wts)
        rows.append({'hypothesis': hyp, 'estimator': 'stacked_ppml_reference_year', 'pct': sp.pct(b),
                     'pct_lo': sp.pct(b - 1.96 * s), 'pct_hi': sp.pct(b + 1.96 * s), 'se_type': 'state cluster'})
        b, s, _ = sun_abraham(P, tr)
        rows.append({'hypothesis': hyp, 'estimator': 'sun_abraham_2021', 'pct': sp.pct(b),
                     'pct_lo': sp.pct(b - 1.96 * s), 'pct_hi': sp.pct(b + 1.96 * s), 'se_type': 'state cluster'})
        imp = imputation(P, tr, ones)
        cs_pct, cs_pts, att = cs_rate(P, tr, ones)
        csh_pct, csh_pts, _ = cs_rate(P, tr, ones, hours=True)
        for x in att:
            att_rows.append(dict(x, hypothesis=hyp))
        print(hyp, 'point estimates', f'{time.time() - t0:.0f}s', flush=True)

        cl_tr = np.zeros(len(P.clusters), bool)
        cl_tr[np.unique(P.cluster_codes[tr])] = True
        G.update(P=P, tr=tr, cl_tr=cl_tr, h_id=h_id)
        with mp.get_context('fork').Pool(8) as pool:
            bs = sorted(pool.map(_boot_one, range(B_BOOT)))
        bi = np.array([x[1] for x in bs])
        bc = np.array([x[2] for x in bs])
        bh = np.array([x[3] for x in bs])
        for i in range(B_BOOT):
            boot_rows.append({'hypothesis': hyp, 'draw': i, 'imputation_pct': bi[i], 'cs_pct': bc[i],
                              'cs_hours_pct': bh[i]})
        pts = {'callaway_santanna_2021_rate': cs_pts, 'callaway_santanna_2021_rate_hours_weighted': csh_pts}
        for est, pt, bb in [('borusyak_jaravel_spiess_2024_poisson', imp, bi), ('callaway_santanna_2021_rate', cs_pct, bc),
                            ('callaway_santanna_2021_rate_hours_weighted', csh_pct, bh)]:
            lo, hi = np.percentile(bb, [2.5, 97.5])
            rows.append({'hypothesis': hyp, 'estimator': est, 'pct': pt, 'pct_lo': lo, 'pct_hi': hi,
                         'boot_se': float(np.std(bb, ddof=1)), 'se_type': f'stratified state bootstrap, {B_BOOT} draws',
                         'att_rate_points': pts.get(est, np.nan)})
        print(hyp, 'bootstrap', f'{time.time() - t0:.0f}s', flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / 'alternative_estimators.csv', index=False)
    pd.DataFrame(att_rows).to_csv(OUT / 'callaway_santanna_att_gt.csv', index=False)
    pd.DataFrame(boot_rows).to_csv(OUT / 'alternative_estimators_bootstrap.csv', index=False)
    print(out.round(3).to_string(index=False))


# ------------------------------------------------------------------------------------------ case types

def run_types():
    a = load()
    cm = base(a, 'covered_site', ['NY', 'OR', 'WA'])
    res, joint, fits = [], [], {}
    for outcome in ['total_dafw_cases', 'djtr_other_cases', 'total_djtr_cases', 'other_cases']:
        r, _ = estimate(cm, outcome, 'pooled')
        fits[outcome] = r
        res.extend(rows_of(r, check='no_trigger_states', hypothesis='H3b_type', outcome=outcome))
    for pair in [('djtr_other_cases', 'total_dafw_cases'), ('total_djtr_cases', 'total_dafw_cases'),
                 ('other_cases', 'total_dafw_cases')]:
        f1, f0 = fits[pair[0]], fits[pair[1]]
        V = pp.joint_cov([f1, f0])
        k1 = len(f1['names'])
        j1, j0 = f1['names'].index('treat_post'), f0['names'].index('treat_post')
        diff = f1['coef'][j1] - f0['coef'][j0]
        se = float(np.sqrt(V[j1, j1] + V[k1 + j0, k1 + j0] - 2 * V[j1, k1 + j0]))
        joint.append({'contrast': pair[0] + ' minus ' + pair[1], 'diff': diff, 'se': se,
                      'p_cluster': 2 * stats.norm.sf(abs(diff / se)), 'coef_1': f1['coef'][j1],
                      'coef_0': f0['coef'][j0]})
    r, _ = estimate(cm, 'dafw_days_cap', 'pooled', exposure='total_dafw_cases')
    res.extend(rows_of(r, check='no_trigger_states', hypothesis='H3b_days', outcome='dafw_days_cap_per_case'))
    pd.DataFrame(res).to_csv(OUT / 'case_types_no_trigger.csv', index=False)
    pd.DataFrame(joint).to_csv(OUT / 'case_types_no_trigger_joint.csv', index=False)
    print(pd.DataFrame(res)[['outcome', 'term', 'pct', 'se', 'p_cluster', 'n_units']].round(3).to_string(index=False))
    print(pd.DataFrame(joint).round(4).to_string(index=False))


if __name__ == '__main__':
    stage = sys.argv[1]
    {'checks': run_checks, 'rc': run_rc, 'alt': run_alt, 'types': run_types}[stage]()
