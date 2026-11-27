"""Raw-SVI slices and an arbitrage-aware surface fit.

Total implied variance per slice: w(k) = a + b [ rho (k - m) + sqrt((k - m)^2 + sigma^2) ],
k = log(K / F). Calibration follows the quasi-explicit method of Zeliade (2009):
for fixed (m, sigma) the problem is a small constrained linear least squares in
(a, c = b sigma rho, d = b sigma); the outer problem in (m, sigma) is solved
with Nelder-Mead from several starts. Butterfly arbitrage is checked with the
Gatheral-Jacquier g(k) function and calendar arbitrage against the previous
slice; both enter the objective as penalties so the fitted surface is free of
static arbitrage on the quoted strike range.
"""
import numpy as np
from scipy.optimize import minimize


# ---------------------------------------------------------------- slice maths
def svi_w(k, p):
    a, b, rho, m, s = p
    km = k - m
    return a + b * (rho * km + np.sqrt(km * km + s * s))


def svi_w_deriv(k, p):
    a, b, rho, m, s = p
    km = k - m
    root = np.sqrt(km * km + s * s)
    w1 = b * (rho + km / root)
    w2 = b * s * s / root ** 3
    return w1, w2


def g_function(k, p):
    """Gatheral-Jacquier (2014): slice is free of butterfly arbitrage iff g(k) >= 0 for all k."""
    w = svi_w(k, p)
    w1, w2 = svi_w_deriv(k, p)
    return (1 - k * w1 / (2 * w)) ** 2 - w1 * w1 / 4 * (1 / w + 0.25) + w2 / 2


def svi_iv(k, T, p):
    return np.sqrt(np.maximum(svi_w(k, p), 1e-12) / T)


# ------------------------------------------------------------------- fitting
def _inner(k, w, wt, m, s, prev_params=None, k_cal=None):
    """Constrained LS in (a, c, d) for fixed (m, s). Returns params and weighted SSE.
    Constraints: |c| <= d (|rho| <= 1), d <= 4 sigma (Lee moment bound b <= 4/(1+|rho|)),
    a + sqrt(d^2 - c^2) >= 0 (w >= 0), and, if prev_params is given, the calendar
    condition w(k) >= w_prev(k) on the grid k_cal, which is linear in (a, c, d)."""
    y = (k - m) / s
    z = np.sqrt(y * y + 1.0)
    A = np.column_stack([np.ones_like(y), y, z])
    wmax = w.max()
    cons = [{"type": "ineq", "fun": lambda x: x[2] - abs(x[1])},
            {"type": "ineq", "fun": lambda x: 4 * s - x[2]},
            {"type": "ineq", "fun": lambda x: x[2]},
            {"type": "ineq", "fun": lambda x: x[0] + np.sqrt(max(x[2] ** 2 - x[1] ** 2, 0.0))}]
    if prev_params is not None:
        yc = (k_cal - m) / s
        Ac = np.column_stack([np.ones_like(yc), yc, np.sqrt(yc * yc + 1.0)])
        w_prev = svi_w(k_cal, prev_params)
        cons.append({"type": "ineq", "fun": lambda x: Ac @ x - w_prev})
    sw = np.sqrt(wt)

    def obj(x):
        r = (A @ x - w) * sw
        return r @ r

    # unconstrained weighted LS as start, projected into the box
    x0, *_ = np.linalg.lstsq(A * sw[:, None], w * sw, rcond=None)
    x0[2] = min(max(x0[2], 1e-6), 4 * s); x0[1] = np.clip(x0[1], -x0[2], x0[2])
    res = minimize(obj, x0, method="SLSQP", constraints=cons, bounds=[(-wmax, wmax), (-4 * s, 4 * s), (1e-8, 4 * s)],
                   options={"maxiter": 200, "ftol": 1e-14})
    a, c, d = res.x
    b = d / s
    rho = np.clip(c / d, -0.999, 0.999) if d > 1e-10 else 0.0
    return np.array([a, b, rho, m, s]), res.fun


def _feasible(p, prev_params, k_grid, tol=-1e-6):
    if g_function(k_grid, p).min() < tol:
        return False
    if prev_params is not None and (svi_w(k_grid, p) - svi_w(k_grid, prev_params)).min() < tol:
        return False
    return True


def fit_svi_slice(k, iv, T, weights=None, prev_params=None, init=None, k_grid=None, penalty=1e3, n_starts=4,
                  ridge=1e-3):
    """Fit one raw-SVI slice to implied vols.

    Stage 1: unconstrained weighted least squares in *vol* space (fast, scipy
    least_squares) from `init` (e.g. the SSVI-equivalent slice), with a small
    ridge toward `init` that keeps poorly identified wings sensible. If the
    result is free of butterfly arbitrage on k_grid and sits above the previous
    slice (calendar), return it.
    Stage 2 (only if stage 1 violates a constraint): quasi-explicit fit with the
    calendar condition as linear constraints and g(k) >= 0 as a penalty."""
    from scipy.optimize import least_squares
    k = np.asarray(k, float); iv = np.asarray(iv, float); w = iv ** 2 * T
    wt = np.ones_like(k) if weights is None else np.asarray(weights, float)
    wt = wt / wt.mean()
    if k_grid is None:
        k_grid = np.linspace(min(k.min(), -0.5) - 0.05, max(k.max(), 0.35) + 0.05, 300)
    k_cal = np.linspace(k_grid[0], k_grid[-1], 60)
    sw = np.sqrt(wt)

    # ---- stage 1
    if init is None:
        init = np.array([0.0, 0.1, -0.5, 0.0, 0.1])
    init = np.asarray(init, float)
    scale = np.array([0.01, 0.1, 0.5, 0.1, 0.1])

    def resid(x):
        a, b, rho, m, s = x
        model = np.sqrt(np.maximum(svi_w(k, x), 1e-12) / T)
        r = sw * (model - iv)
        reg = np.sqrt(ridge) * (x - init) / scale
        lee = 10.0 * max(b * (1 + abs(rho)) - 2.0, 0.0)      # Lee moment bound on wing slopes
        return np.concatenate([r, reg, [lee]])

    lb = [-1.0, 1e-6, -0.999, -1.0, 1e-4]; ub = [1.0, 20.0, 0.999, 1.0, 2.0]
    x0 = np.clip(init, lb, ub)
    res = least_squares(resid, x0, bounds=(lb, ub), method="trf", xtol=1e-12, ftol=1e-12, max_nfev=2000)
    p = res.x
    if _feasible(p, prev_params, k_grid):
        return p

    # ---- stage 2: constrained quasi-explicit fit; keep the best *feasible* candidate
    def wrmse(pp):
        return float(np.sqrt(np.mean((sw * (np.sqrt(np.maximum(svi_w(k, pp), 1e-12) / T) - iv)) ** 2)))

    def outer(x):
        m, s = x[0], np.exp(x[1])
        pp, sse = _inner(k, w, wt, m, s, prev_params, k_cal)
        g = g_function(k_grid, pp)
        return sse + penalty * np.sum(np.minimum(g, 0.0) ** 2)

    candidates = []
    starts = [(p[3], np.log(p[4])), (init[3], np.log(init[4])), (0.0, np.log(0.1)), (0.5 * (k.min() + k.max()), np.log(0.2))][:n_starts]
    for x0 in starts:
        r2 = minimize(outer, np.array(x0), method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-12, "maxiter": 300})
        m, s = r2.x[0], np.exp(r2.x[1])
        pp, _ = _inner(k, w, wt, m, s, prev_params, k_cal)
        candidates.append(pp)
    candidates.append(init)                      # SSVI-equivalent slice as a last resort
    feasible = [pp for pp in candidates if _feasible(pp, prev_params, k_grid)]
    if feasible:
        return min(feasible, key=wrmse)
    # no feasible candidate: the quotes themselves violate the constraint (e.g. calendar
    # arbitrage between stale slices); return the data-faithful stage-1 fit and let the
    # surface-level arbitrage report flag it.
    return p


class SVISurface:
    """Collection of SVI slices; interpolation in total variance across maturities
    (linear in w at fixed k, which preserves calendar monotonicity)."""

    def __init__(self):
        self.T = []
        self.params = []

    def add(self, T, p):
        self.T.append(T); self.params.append(np.asarray(p))

    def total_variance(self, k, T):
        Ts = np.array(self.T)
        if T <= Ts[0]:
            return svi_w(k, self.params[0]) * T / Ts[0]
        if T >= Ts[-1]:
            return svi_w(k, self.params[-1]) * T / Ts[-1]
        i = np.searchsorted(Ts, T) - 1
        w0, w1 = svi_w(k, self.params[i]), svi_w(k, self.params[i + 1])
        lam = (T - Ts[i]) / (Ts[i + 1] - Ts[i])
        return (1 - lam) * w0 + lam * w1

    def iv(self, k, T):
        return np.sqrt(np.maximum(self.total_variance(k, T), 1e-12) / T)

    def arbitrage_report(self, k_grid=np.linspace(-0.4, 0.3, 300)):
        """Min g(k) per slice and min calendar spread between consecutive slices."""
        g_min = [float(g_function(k_grid, p).min()) for p in self.params]
        cal_min = [float((svi_w(k_grid, self.params[i + 1]) - svi_w(k_grid, self.params[i])).min()) for i in range(len(self.params) - 1)]
        return dict(min_g=g_min, min_calendar=cal_min, butterfly_free=all(g >= -1e-10 for g in g_min),
                    calendar_free=all(c >= -1e-10 for c in cal_min))


# ---------------------------------------------------------------------- SSVI
def ssvi_phi(theta, eta, gamma):
    return eta / (theta ** gamma * (1.0 + theta) ** (1.0 - gamma))


def ssvi_w(k, theta, rho, eta, gamma):
    phi = ssvi_phi(theta, eta, gamma)
    pk = phi * k
    return 0.5 * theta * (1.0 + rho * pk + np.sqrt((pk + rho) ** 2 + 1.0 - rho * rho))


def ssvi_to_raw(theta, rho, eta, gamma):
    """Equivalent raw-SVI parameters of an SSVI slice."""
    phi = ssvi_phi(theta, eta, gamma)
    return np.array([0.5 * theta * (1 - rho * rho), 0.5 * theta * phi, rho, -rho / phi, np.sqrt(1 - rho * rho) / phi])


def ssvi_arbitrage_free(thetas, rho, eta, gamma):
    """Gatheral-Jacquier (2014) sufficient conditions for the power-law SSVI:
    theta_T non-decreasing, and for every slice theta*phi*(1+|rho|) <= 4 and
    theta*phi^2*(1+|rho|) <= 4 (butterfly); gamma in [0,1] with eta(1+|rho|) <= 2 gives calendar."""
    thetas = np.asarray(thetas)
    phi = ssvi_phi(thetas, eta, gamma)
    return bool(np.all(np.diff(thetas) >= 0) and np.all(thetas * phi * (1 + abs(rho)) <= 4) and np.all(thetas * phi ** 2 * (1 + abs(rho)) <= 4)
                and 0 <= gamma <= 1 and eta * (1 + abs(rho)) <= 2)


def fit_ssvi(quotes, theta_T, n_starts=6):
    """Global fit of (rho, eta, gamma) given the ATM total-variance term structure theta_T
    (dict T -> theta). quotes: DataFrame with k, iv, T, weight. Residuals in vol space."""
    k = quotes.k.values; T = quotes["T"].values; iv = quotes.iv.values
    wt = quotes.weight.values / quotes.weight.values.mean()
    theta = np.array([theta_T[t] for t in T])
    thetas_sorted = np.array(sorted(set(theta_T.values())))

    def resid(x):
        rho, eta, gamma = x
        w = ssvi_w(k, theta, rho, eta, gamma)
        return np.sqrt(wt) * (np.sqrt(np.maximum(w, 1e-12) / T) - iv)

    def obj(x):
        rho, eta, gamma = x
        pen = 0.0
        # constraints as penalties so Nelder-Mead/L-BFGS can be used
        pen += max(eta * (1 + abs(rho)) - 2, 0) ** 2
        phi = ssvi_phi(thetas_sorted, eta, gamma)
        pen += np.sum(np.maximum(thetas_sorted * phi * (1 + abs(rho)) - 4, 0) ** 2)
        pen += np.sum(np.maximum(thetas_sorted * phi ** 2 * (1 + abs(rho)) - 4, 0) ** 2)
        r = resid(x)
        return r @ r + 1e3 * pen

    best = None
    rng = np.random.default_rng(0)
    for i in range(n_starts):
        x0 = np.array([-0.7, 1.0, 0.4]) if i == 0 else np.array([rng.uniform(-0.95, 0.0), rng.uniform(0.3, 2.0), rng.uniform(0.05, 0.95)])
        res = minimize(obj, x0, method="L-BFGS-B", bounds=[(-0.999, 0.999), (0.01, 10.0), (0.0, 1.0)])
        if best is None or res.fun < best.fun:
            best = res
    return best.x


def atm_total_variance(quotes, bandwidth=0.03):
    """theta_T estimate per expiry: local quadratic fit of total variance in k around 0."""
    out = {}
    for T, g in quotes.groupby("T"):
        k = g.k.values; w = g.iv.values ** 2 * T
        wt = np.exp(-0.5 * (k / bandwidth) ** 2) * g.weight.values
        A = np.column_stack([np.ones_like(k), k, k * k])
        sw = np.sqrt(wt / wt.mean())
        coef, *_ = np.linalg.lstsq(A * sw[:, None], w * sw, rcond=None)
        out[T] = max(coef[0], 1e-8)
    # enforce monotonicity (calendar) with a cumulative max
    Ts = sorted(out); run = 0.0
    for T in Ts:
        run = max(run, out[T]); out[T] = run
    return out
