"""Poisson pseudo-maximum-likelihood (PPML) for stacked panels with site-by-stack fixed effects.

The site-by-stack fixed effect is concentrated out of the Poisson likelihood, which leaves a multinomial
likelihood over the years of every unit (Hausman et al., 1984). Data are held as balanced arrays
of units by years, with missing site-years given zero exposure. Year-by-stack effects and the treatment terms
are solved by Newton steps with a line search. Standard errors are clustered by state with the G/(G-1)
correction. Wing et al. (2024) weights are constant within a unit.
"""
import numpy as np
import pandas as pd

YEARS = np.arange(2018, 2026)


def wing_weights(units):
    """Wing et al. (2024) weights from a unit table with columns stack and treated (one row per unit)."""
    n = units.groupby(['stack', 'treated']).size().unstack(fill_value=0)
    nd, nc = n[True].sum(), n[False].sum()
    wc = (n[True] / nd) / (n[False] / nc)
    return np.where(units['treated'].values, 1.0, units['stack'].map(wc).values)


class Panel:
    """Balanced arrays (units by years) built from long site-year rows of one estimation sample."""

    def __init__(self, df, outcome, exposure='hours', years=YEARS, unit_cols=('site_id', 'stack'),
                 weight=None, cluster='state_ref',
                 extra=('amazon_ref', 'industry_group', 'naics_ref', 'employees_ref', 'state_ref')):
        d = df[df['year'].isin(years)]
        d = d[d[exposure] > 0]
        key = d[list(unit_cols)].astype(str).agg('|'.join, axis=1)
        ucode, uniq = pd.factorize(key)
        self.years = np.asarray(years)
        tcode = np.searchsorted(self.years, d['year'].values)
        U, T = len(uniq), len(self.years)
        self.y = np.zeros((U, T))
        self.e = np.zeros((U, T))
        self.y[ucode, tcode] = d[outcome].values
        self.e[ucode, tcode] = d[exposure].values
        self.obs = self.e > 0
        first = ~pd.Series(ucode).duplicated().values
        cols = list(dict.fromkeys(['stack', 'treated', cluster, 'site_id']
                                  + [c for c in extra if c in d.columns]))
        u = d.loc[first, cols].copy()
        u.index = ucode[first]
        u = u.sort_index()
        self.units = u.reset_index(drop=True)
        self.stack_codes, self.stacks = pd.factorize(self.units['stack'], sort=True)
        self.cluster_codes, self.clusters = pd.factorize(self.units[cluster], sort=True)
        self.w = np.ones(U) if weight is None else d.loc[first, weight].values[np.argsort(ucode[first])]
        self._long = (ucode, tcode, d.index.values)
        self.Y = self.y.sum(1)
        self.keep = self.Y > 0

    def unit_array(self, series):
        """Unit-level values (one per unit) from a column of the long rows."""
        ucode, _, idx = self._long
        out = np.zeros(len(self.units))
        out[ucode] = series.loc[idx].values
        return out

    def year_array(self, series):
        """Unit-by-year array from a column of the long rows (zero where the site-year is missing)."""
        ucode, tcode, idx = self._long
        out = np.zeros(self.y.shape)
        out[ucode, tcode] = series.loc[idx].values
        return out


def fit(panel, D, names, w=None, keep=None, theta0=None, tol=1e-9, maxit=100, se=True):
    """Fit the concentrated PPML.

    D is an array (K, U, T) of treatment regressors. Year-by-stack effects are added for every stack, with
    the first year of every stack as the base. Returns a dict with coefficients, the clustered covariance,
    the unit scores and the inverse Hessian.
    """
    w = panel.w if w is None else w
    keep = panel.keep if keep is None else (keep & panel.keep)
    y, e, obs = panel.y[keep], panel.e[keep], panel.obs[keep]
    Dk = D[:, keep, :]
    wk, Yk = w[keep], panel.Y[keep]
    present, sc = np.unique(panel.stack_codes[keep], return_inverse=True)
    S, T, K = len(present), len(panel.years), D.shape[0]
    # Year-by-stack columns, excluding the first year of every stack.
    lam_idx = [(s, t) for s in range(S) for t in range(1, T)]
    L = len(lam_idx)
    loge = np.where(obs, np.log(np.where(obs, e, 1.0)), -np.inf)
    theta = np.zeros(L + K) if theta0 is None else theta0.copy()

    def eta_of(th):
        lam = np.zeros((S, T))
        lam[:, 1:] = th[:L].reshape(S, T - 1)
        return loge + lam[sc] + np.tensordot(th[L:], Dk, axes=1)

    def probs(th):
        eta = eta_of(th)
        m = eta.max(1, keepdims=True)
        ex = np.where(obs, np.exp(eta - m), 0.0)
        tot = ex.sum(1, keepdims=True)
        return ex / tot, (np.log(tot[:, 0]) + m[:, 0])

    def loglik(th):
        p, _ = probs(th)
        with np.errstate(divide='ignore'):
            lp = np.where(obs & (y > 0), np.log(np.where(p > 0, p, 1.0)), 0.0)
        return float((wk[:, None] * y * lp).sum())

    def grad_hess(th):
        p, _ = probs(th)
        c = wk * Yk
        r = wk[:, None] * (y - Yk[:, None] * p)                       # U x T
        # Gradient
        g_lam = np.zeros((S, T))
        np.add.at(g_lam, sc, r)
        g_beta = np.einsum('kut,ut->k', Dk, r)
        g = np.concatenate([g_lam[:, 1:].ravel(), g_beta])
        # Hessian pieces
        H = np.zeros((L + K, L + K))
        cp = c[:, None] * p                                              # U x T
        Dbar = np.einsum('kut,ut->ku', Dk, p)                            # K x U
        for s in range(S):
            m = sc == s
            ps, cs = p[m], c[m]
            A = np.diag(cp[m].sum(0)) - (ps * cs[:, None]).T @ ps          # T x T
            sl = slice(s * (T - 1), (s + 1) * (T - 1))
            H[sl, sl] = -A[1:, 1:]
            # cross with beta: sum_u c [p_ut D_kut - p_ut Dbar_ku]
            Ds = Dk[:, m, :]
            B = np.einsum('ut,kut->kt', cp[m], Ds) - np.einsum('ut,ku->kt', cp[m], Dbar[:, m])
            H[sl, L:] = -B[:, 1:].T
            H[L:, sl] = -B[:, 1:]
        Bbb = np.einsum('ut,kut,jut->kj', cp, Dk, Dk) - np.einsum('u,ku,ju->kj', c, Dbar, Dbar)
        H[L:, L:] = -Bbb
        return g, H, r

    ll = loglik(theta)
    converged = False
    it = -1
    for it in range(maxit):
        g, H, _ = grad_hess(theta)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        a = 1.0
        while True:
            th_new = theta - a * step
            ll_new = loglik(th_new)
            if ll_new >= ll - 1e-12 or a < 1e-6:
                break
            a /= 2
        dec = ll_new - ll
        theta, ll = th_new, ll_new
        if np.max(np.abs(a * step)) < tol or abs(dec) < tol * (1 + abs(ll)):
            converged = True
            break
    out = {'names': list(names), 'coef': theta[L:], 'theta': theta, 'converged': converged, 'iter': it + 1,
           'loglik': ll, 'n_units': int(keep.sum()), 'n_obs': int(obs.sum()),
           'n_clusters': int(len(np.unique(panel.cluster_codes[keep])))}
    if se:
        g, H, r = grad_hess(theta)
        # A stack-year with no site-years (a dropped partial year) gives an exact zero row and column in H.
        # The pseudo-inverse then equals the inverse of the identified block.
        try:
            Hinv = np.linalg.pinv(H) if maxit == 0 else np.linalg.inv(H)
        except np.linalg.LinAlgError:
            Hinv = np.linalg.pinv(H)
        # Unit scores for all parameters.
        su_lam = np.zeros((len(r), S, T))
        su_lam[np.arange(len(r)), sc, :] = r
        su = np.concatenate([su_lam[:, :, 1:].reshape(len(r), -1), np.einsum('kut,ut->uk', Dk, r)], axis=1)
        cl = panel.cluster_codes[keep]
        G = len(np.unique(cl))
        Sg = np.zeros((cl.max() + 1, su.shape[1]))
        np.add.at(Sg, cl, su)
        V = Hinv @ (Sg.T @ Sg) @ Hinv * G / (G - 1)
        out.update({'V': V[L:, L:], 'se': np.sqrt(np.diag(V[L:, L:])), 'Hinv': Hinv, 'Sg': Sg, 'L': L, 'H': H,
                    'cluster_index': np.unique(cl)})
    return out


def lincom(res, weights):
    """Linear combination of coefficients with its clustered standard error."""
    a = np.asarray(weights, float)
    return float(a @ res['coef']), float(np.sqrt(a @ res['V'] @ a))


def joint_cov(results):
    """Clustered covariance of the treatment coefficients of several fits on the same clusters."""
    blocks, Ss = [], []
    G = max(r['Sg'].shape[0] for r in results)
    for r in results:
        L = r['L']
        Hinv = r['Hinv']
        Sg = np.zeros((G, r['Sg'].shape[1]))
        Sg[:r['Sg'].shape[0]] = r['Sg']
        # influence of the treatment coefficients by cluster
        Ss.append(Sg @ Hinv[:, L:])
    Z = np.concatenate(Ss, axis=1)
    nG = len(np.unique(np.concatenate([r['cluster_index'] for r in results])))
    return Z.T @ Z * nG / (nG - 1)


def trend_sample(panel, keep=None):
    """Units that can carry a site trend: at least three observed years, and DART cases in more than one
    year or in one year that is not the first or last observed year (otherwise the trend is infinite)."""
    keep = panel.keep if keep is None else (keep & panel.keep)
    obs = panel.obs
    n = obs.sum(1)
    T = obs.shape[1]
    tt = np.arange(T)[None, :]
    first = np.where(obs, tt, T).min(1)
    last = np.where(obs, tt, -1).max(1)
    pos = obs & (panel.y > 0)
    npos = pos.sum(1)
    tpos = np.where(pos, tt, -1).max(1)
    edge_single = (npos == 1) & ((tpos == first) | (tpos == last))
    return keep & (n >= 3) & ~edge_single


def fit_trend(panel, D, names, w=None, keep=None, theta0=None, tol=1e-8, maxit=100, se=True):
    """Concentrated PPML with a linear trend for every unit as well as the unit fixed effect.

    eta_ut = log e_ut + lambda_{s(u),t} + gamma_u * tau_t + D_ut beta. The unit fixed effect is
    concentrated out as in fit(). The unit trends gamma_u are solved unit by unit for given (lambda, beta),
    and (lambda, beta) take Newton steps on the profile likelihood, whose Hessian is the Schur complement
    of the unit-trend block. A unit trend and a linear trend in the year-by-stack effects are collinear, so
    the first and the last year of every stack are both base years. Clustered standard errors use the
    profile scores, which equal the scores of (lambda, beta) at the estimate because every unit-trend score
    is zero there.
    """
    w = panel.w if w is None else w
    keep = trend_sample(panel, keep) & (w > 0)        # a unit with zero weight adds nothing and has no trend
    y, e, obs = panel.y[keep], panel.e[keep], panel.obs[keep]
    Dk = D[:, keep, :]
    wk, Yk = w[keep], panel.Y[keep]
    present, sc = np.unique(panel.stack_codes[keep], return_inverse=True)
    S, T, K = len(present), len(panel.years), D.shape[0]
    tau = (panel.years - panel.years.mean()).astype(float)
    free = list(range(1, T - 1))                     # year columns with a coefficient, first and last are base
    F = len(free)
    L = S * F
    loge = np.where(obs, np.log(np.where(obs, e, 1.0)), -np.inf)
    U = len(y)
    gam = np.zeros(U)
    theta = np.zeros(L + K) if theta0 is None else theta0.copy()

    def base_eta(th):
        lam = np.zeros((S, T))
        lam[:, free] = th[:L].reshape(S, F)
        return loge + lam[sc] + np.tensordot(th[L:], Dk, axes=1)

    def probs(eta):
        m = eta.max(1, keepdims=True)
        ex = np.where(obs, np.exp(eta - m), 0.0)
        return ex / ex.sum(1, keepdims=True)

    def solve_gamma(a, g0, it_max=200):
        g = g0.copy()
        for _ in range(it_max):
            p = probs(a + g[:, None] * tau[None, :])
            mt = (p * tau).sum(1)
            vt = (p * tau ** 2).sum(1) - mt ** 2
            grad = (y * tau).sum(1) - Yk * mt
            hess = Yk * vt
            step = np.clip(grad / np.maximum(hess, 1e-300), -1.0, 1.0)
            g = g + step
            if np.max(np.abs(step)) < 1e-11:
                break
        return g

    def loglik(th, g0):
        a = base_eta(th)
        g = solve_gamma(a, g0)
        p = probs(a + g[:, None] * tau[None, :])
        with np.errstate(divide='ignore'):
            lp = np.where(obs & (y > 0), np.log(np.where(p > 0, p, 1.0)), 0.0)
        return float((wk[:, None] * y * lp).sum()), g

    def pieces(th, g):
        eta = base_eta(th) + g[:, None] * tau[None, :]
        p = probs(eta)
        c = wk * Yk
        r = wk[:, None] * (y - Yk[:, None] * p)
        # scores and Hessian of theta, as in fit(), on the free years
        g_lam = np.zeros((S, T))
        np.add.at(g_lam, sc, r)
        g_beta = np.einsum('kut,ut->k', Dk, r)
        gth = np.concatenate([g_lam[:, free].ravel(), g_beta])
        H = np.zeros((L + K, L + K))
        cp = c[:, None] * p
        Dbar = np.einsum('kut,ut->ku', Dk, p)
        for s in range(S):
            m = sc == s
            ps, cs = p[m], c[m]
            A = np.diag(cp[m].sum(0)) - (ps * cs[:, None]).T @ ps
            sl = slice(s * F, (s + 1) * F)
            H[sl, sl] = -A[np.ix_(free, free)]
            Ds = Dk[:, m, :]
            B = np.einsum('ut,kut->kt', cp[m], Ds) - np.einsum('ut,ku->kt', cp[m], Dbar[:, m])
            H[sl, L:] = -B[:, free].T
            H[L:, sl] = -B[:, free]
        H[L:, L:] = -(np.einsum('ut,kut,jut->kj', cp, Dk, Dk) - np.einsum('u,ku,ju->kj', c, Dbar, Dbar))
        # unit-trend block and its cross terms
        mt = (p * tau).sum(1)
        hg = -c * ((p * tau ** 2).sum(1) - mt ** 2)                     # U
        q = cp * (tau[None, :] - mt[:, None])                            # U x T, d(-r)/d gamma
        Cl = np.zeros((L, U))
        for s in range(S):
            m = np.where(sc == s)[0]
            Cl[s * F:(s + 1) * F][:, m] = -q[m][:, free].T
        Cb = -np.einsum('kut,ut->ku', Dk, q)
        C = np.concatenate([Cl, Cb])                                     # (L+K) x U
        Hp = H - (C / hg[None, :]) @ C.T
        return gth, Hp, r

    ll, gam = loglik(theta, gam)
    converged = False
    it = -1
    for it in range(maxit):
        gth, Hp, _ = pieces(theta, gam)
        try:
            step = np.linalg.solve(Hp, gth)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(Hp, gth, rcond=None)[0]
        a = 1.0
        while True:
            th_new = theta - a * step
            ll_new, g_new = loglik(th_new, gam)
            if ll_new >= ll - 1e-12 or a < 1e-6:
                break
            a /= 2
        dec = ll_new - ll
        theta, ll, gam = th_new, ll_new, g_new
        if np.max(np.abs(a * step)) < tol or abs(dec) < tol * (1 + abs(ll)):
            converged = True
            break
    out = {'names': list(names), 'coef': theta[L:], 'theta': theta, 'gamma': gam, 'converged': converged,
           'iter': it + 1, 'loglik': ll, 'n_units': int(keep.sum()), 'n_obs': int(obs.sum()),
           'n_clusters': int(len(np.unique(panel.cluster_codes[keep]))), 'keep': keep}
    if se:
        gth, Hp, r = pieces(theta, gam)
        try:
            Hinv = np.linalg.inv(Hp)
        except np.linalg.LinAlgError:
            Hinv = np.linalg.pinv(Hp)
        su_lam = np.zeros((U, S, T))
        su_lam[np.arange(U), sc, :] = r
        su = np.concatenate([su_lam[:, :, free].reshape(U, -1), np.einsum('kut,ut->uk', Dk, r)], axis=1)
        cl = panel.cluster_codes[keep]
        G = len(np.unique(cl))
        Sg = np.zeros((cl.max() + 1, su.shape[1]))
        np.add.at(Sg, cl, su)
        V = Hinv @ (Sg.T @ Sg) @ Hinv * G / (G - 1)
        out.update({'V': V[L:, L:], 'se': np.sqrt(np.diag(V[L:, L:])), 'L': L})
    return out
