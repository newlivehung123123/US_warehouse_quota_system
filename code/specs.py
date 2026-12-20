"""Specifications shared by the estimate, inference and robustness scripts.

Every function works on a ppml_panel.Panel. Treatment timing comes from the law of the stack, so the
same functions build placebo laws in comparison states.
"""
import numpy as np
import pandas as pd

LAW = {'CA': (2022, False), 'NY': (2023, True), 'MN': (2023, True), 'WA': (2024, True), 'OR': (2025, False)}
TREATED = ['CA', 'NY', 'MN', 'WA', 'OR']


def time_arrays(panel, shift=0, years=None):
    """Event time, full post-law years and partial years for every unit and year."""
    st = panel.units['stack'].values
    T = np.array([LAW[s][0] for s in st]) - shift
    partial = np.array([LAW[s][1] for s in st])
    yrs = panel.years[None, :]
    et = yrs - T[:, None]
    part = partial[:, None] & (et == 0)
    post = et >= np.where(partial, 1, 0)[:, None]
    return et, post.astype(float), part.astype(float)


def wing(stack_codes, tr, keep, n_stacks):
    """Wing et al. (2024) weights for the units in keep, treated weight one."""
    nd = np.bincount(stack_codes[keep & tr], minlength=n_stacks).astype(float)
    nc = np.bincount(stack_codes[keep & ~tr], minlength=n_stacks).astype(float)
    with np.errstate(divide='ignore', invalid='ignore'):
        wc = (nd / nd.sum()) / (nc / nc.sum())
    w = np.where(tr, 1.0, wc[stack_codes])
    return np.where(keep, np.nan_to_num(w), 0.0)


def design(panel, tr, kind, shift=0):
    """Treatment regressors (K, U, T) and names for one specification.

    kind is pooled, event, amazon or industry. tr is a boolean array of treated units.
    """
    et, post, part = time_arrays(panel, shift)
    t = tr.astype(float)[:, None]
    if kind == 'pooled':
        D, names = [t * post, t * part], ['treat_post', 'treat_partial']
    elif kind == 'event':
        ks = sorted(set(np.unique(et[tr])) - {-1})
        D = [t * (et == k) for k in ks]
        names = ['event_%d' % k for k in ks]
    elif kind == 'amazon':
        a = panel.units['amazon_ref'].values.astype(float)[:, None]
        D = [t * post, t * post * a, t * part, t * part * a]
        names = ['treat_post', 'treat_post_x_amazon', 'treat_partial', 'treat_partial_x_amazon']
    elif kind == 'industry':
        g = panel.units['industry_group'].values
        wh = (g == 'warehousing_and_ecommerce').astype(float)[:, None]
        co = (g == 'courier').astype(float)[:, None]
        D = [t * post, t * post * wh, t * post * co, t * part, t * part * wh, t * part * co]
        names = ['treat_post', 'treat_post_x_warehousing', 'treat_post_x_courier', 'treat_partial',
                 'treat_partial_x_warehousing', 'treat_partial_x_courier']
    else:
        raise ValueError(kind)
    D = np.stack(D)
    return D, names


def drop_empty(D, names, panel, keep):
    """Drop regressors that are zero for every unit that enters the likelihood."""
    k = keep & panel.keep
    use = [j for j in range(D.shape[0]) if np.any(D[j][k] * panel.obs[k])]
    return D[use], [names[j] for j in use]


def ols_fe(panel, ylog, D, names, w, keep, obs=None):
    """Weighted least squares with unit and year-by-stack effects, clustered by state.

    ylog is a (U, T) array of the outcome. Used for log employees and log hours.
    """
    obs = panel.obs if obs is None else obs
    S, T = len(panel.stacks), len(panel.years)
    sc = panel.stack_codes
    cols = [D[j] for j in range(D.shape[0])]
    for s in range(S):
        for t in range(1, T):
            z = np.zeros(obs.shape)
            z[sc == s, t] = 1.0
            cols.append(z)
    X = np.stack(cols)                                   # P x U x T
    o = obs & keep[:, None]
    n = o.sum(1)
    u = n >= 2
    o = o & u[:, None]
    n = np.where(u, n, 1)

    def dm(a):
        m = (a * o).sum(-1) / n
        return np.where(o, a - m[..., None], 0.0)

    Xd = dm(X)
    yd = dm(ylog)
    ww = w[:, None] * o
    A = np.einsum('put,qut,ut->pq', Xd, Xd, ww)
    b = np.einsum('put,ut,ut->p', Xd, yd, ww)
    # Columns that are zero on the estimation sample (a stack-year with no site-years left after a
    # placebo assignment) are dropped before solving. The other coefficients are unchanged by the drop.
    dg = np.diag(A)
    ok = dg > 1e-10 * dg.max()
    Ak = A[np.ix_(ok, ok)]
    try:
        bk = np.linalg.solve(Ak, b[ok])
        Akinv = np.linalg.inv(Ak)
    except np.linalg.LinAlgError:
        Akinv = np.linalg.pinv(Ak)
        bk = Akinv @ b[ok]
    beta = np.zeros(len(b))
    beta[ok] = bk
    e = yd - np.tensordot(beta, Xd, axes=1)
    su = np.einsum('put,ut->up', Xd, ww * e)
    cl = panel.cluster_codes
    Sg = np.zeros((cl.max() + 1, len(beta)))
    np.add.at(Sg, cl[u & keep], su[u & keep])
    G = len(np.unique(cl[u & keep]))
    Ainv = np.full(A.shape, np.nan)
    Ainv[np.ix_(ok, ok)] = Akinv
    Sk = Sg[:, ok]
    V = np.full(A.shape, np.nan)
    V[np.ix_(ok, ok)] = Akinv @ (Sk.T @ Sk) @ Akinv * G / (G - 1)
    beta[~ok] = np.nan
    K = D.shape[0]
    return {'names': names, 'coef': beta[:K], 'se': np.sqrt(np.diag(V)[:K]), 'V': V[:K, :K],
            'n_units': int((u & keep).sum()), 'n_obs': int(o.sum()), 'n_clusters': G}


def pct(b):
    return 100 * (np.exp(b) - 1)
