"""Heston (1993) pricing by Carr-Madan FFT and calibration to an IV surface.

Characteristic function in the Albrecher et al. (2007) form (no branch-cut
problems for long maturities). Prices are computed on the forward: undiscounted
call price C(k) as a function of log-moneyness k = log(K/F); the discount factor
is applied afterwards and OTM puts follow from parity.
"""
import time

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

from .black import implied_vol

PARAM_NAMES = ["v0", "kappa", "theta", "sigma", "rho"]


def heston_cf(u, T, v0, kappa, theta, sigma, rho):
    """E[exp(i u X_T)], X_T = log(S_T/F_T) (martingale: cf(-i) = 1)."""
    a = kappa * theta
    s2 = sigma * sigma
    xi = kappa - rho * sigma * 1j * u
    d = np.sqrt(xi * xi + s2 * (u * u + 1j * u))
    g = (xi - d) / (xi + d)
    e = np.exp(-d * T)
    C = a / s2 * ((xi - d) * T - 2.0 * np.log((1.0 - g * e) / (1.0 - g)))
    D = (xi - d) / s2 * (1.0 - e) / (1.0 - g * e)
    return np.exp(C + D * v0)


def carr_madan_fft(T, params, alpha=1.5, N=4096, eta=0.25):
    """Carr-Madan (1999): undiscounted call price on a grid of log-moneyness.
    Returns (k_grid, call_over_F) with call prices normalised by the forward (F = 1)."""
    v0, kappa, theta, sigma, rho = params
    lam = 2.0 * np.pi / (N * eta)
    b = 0.5 * N * lam
    v = np.arange(N) * eta
    k = -b + lam * np.arange(N)
    psi = heston_cf(v - (alpha + 1) * 1j, T, v0, kappa, theta, sigma, rho) / (alpha ** 2 + alpha - v ** 2 + 1j * (2 * alpha + 1) * v)
    simpson = (3.0 + (-1.0) ** (np.arange(N) + 1)) / 3.0
    simpson[0] = 1.0 / 3.0
    x = np.exp(1j * b * v) * psi * eta * simpson
    fft = np.fft.fft(x)
    call = np.exp(-alpha * k) / np.pi * fft.real
    return k, call


def heston_call_fft(k_query, T, params, **kw):
    """Undiscounted call/F at the requested log-moneyness values (cubic interpolation on the FFT grid)."""
    k, call = carr_madan_fft(T, params, **kw)
    mask = (k > -1.5) & (k < 1.5)
    cs = CubicSpline(k[mask], call[mask])
    return cs(np.asarray(k_query, float))


def heston_call_quadrature(k_query, T, params, n=4000, u_max=1000.0):
    """Reference pricer: Lewis (2001) single integral with composite Gauss-Legendre,
    evaluated strike by strike (the 'naive' method the FFT is benchmarked against)."""
    v0, kappa, theta, sigma, rho = params
    x, w = np.polynomial.legendre.leggauss(n)
    u = 0.5 * u_max * (x + 1.0); wu = 0.5 * u_max * w
    cf = heston_cf(u - 0.5j, T, v0, kappa, theta, sigma, rho)
    out = []
    for kq in np.atleast_1d(k_query):
        integrand = (np.exp(-1j * u * kq) * cf / (u * u + 0.25)).real   # k = log(K/F)
        out.append(1.0 - np.exp(0.5 * kq) / np.pi * np.sum(wu * integrand))
    return np.array(out)


def heston_iv(quotes, params, pricer=heston_call_fft):
    """Model implied vols for a quotes DataFrame (needs columns k, T, put_call)."""
    iv = np.full(len(quotes), np.nan)
    for T, g in quotes.groupby("T"):
        idx = quotes.index.get_indexer(g.index)
        call = pricer(g.k.values, T, params)
        K = np.exp(g.k.values)                       # F = 1 normalisation
        is_call = (g.put_call == "C").values
        price = np.where(is_call, call, call - 1.0 + K)   # put = call - F + K
        iv[idx] = implied_vol(price, 1.0, K, T, is_call)
    return iv


def heston_price(quotes, params, pricer=heston_call_fft):
    """Model OTM prices / F for a quotes DataFrame (columns k, T, put_call)."""
    out = np.full(len(quotes), np.nan)
    for T, g in quotes.groupby("T"):
        idx = quotes.index.get_indexer(g.index)
        call = pricer(g.k.values, T, params)
        K = np.exp(g.k.values)
        out[idx] = np.where((g.put_call == "C").values, call, call - 1.0 + K)
    return out


def calibrate_heston(quotes, x0=None, n_starts=3, verbose=False):
    """Least-squares calibration on vega-weighted price residuals
    (price_model - price_mkt) / vega_mkt, i.e. a first-order implied-vol error that
    stays finite and differentiable even where the model price is below intrinsic.
    Residuals are additionally weighted by sqrt(quotes.weight). Reported errors are
    computed afterwards in true implied-vol space."""
    t0 = time.time()
    wt = np.sqrt(quotes.weight.values / quotes.weight.values.mean())
    target = quotes.iv.values
    K = np.exp(quotes.k.values); is_call = (quotes.put_call == "C").values; Tq = quotes["T"].values
    from .black import black_price, black_vega
    mkt_price = black_price(1.0, K, target, Tq, is_call)          # F = 1 units
    vega = np.maximum(black_vega(1.0, K, target, Tq), 1e-4)

    def resid(x):
        model = heston_price(quotes, x)
        return wt * (model - mkt_price) / vega

    lb = [1e-4, 0.05, 1e-4, 0.05, -0.999]
    ub = [1.0, 20.0, 1.0, 5.0, 0.0]
    starts = [np.array([0.02, 2.0, 0.03, 0.8, -0.7])]
    rng = np.random.default_rng(1)
    while len(starts) < n_starts:
        starts.append(np.array([rng.uniform(0.01, 0.06), rng.uniform(0.5, 6.0), rng.uniform(0.01, 0.08), rng.uniform(0.3, 2.0), rng.uniform(-0.95, -0.3)]))
    if x0 is not None:
        starts = [np.clip(np.asarray(x0, float), lb, ub)] + starts[: max(n_starts - 1, 0)]
    best = None
    for s in starts:
        res = least_squares(resid, s, bounds=(lb, ub), method="trf", xtol=1e-10, ftol=1e-10, max_nfev=300)
        if verbose:
            print("start", np.round(s, 3), "->", np.round(res.x, 4), "cost", res.cost)
        if best is None or res.cost < best.cost:
            best = res
    p = best.x
    model = heston_iv(quotes, p)
    err = (model - target) * 100.0
    out = dict(params=dict(zip(PARAM_NAMES, p.tolist())), x=p, rmse=float(np.sqrt(np.nanmean(err ** 2))),
               mae=float(np.nanmean(np.abs(err))), n_quotes=int(len(quotes)), seconds=time.time() - t0,
               n_fev=int(best.nfev), feller=bool(2 * p[1] * p[2] > p[3] ** 2))
    df = quotes.assign(err=err)
    out["rmse_by_T"] = {float(T): float(np.sqrt(np.nanmean(g.err ** 2))) for T, g in df.groupby("T")}
    bucket = np.where(df.k < -0.1, "put_wing(k<-0.1)", np.where(df.k > 0.05, "call_wing(k>0.05)", "near_atm"))
    out["rmse_by_moneyness"] = {b: float(np.sqrt(np.nanmean(df.err[bucket == b] ** 2))) for b in np.unique(bucket)}
    out["model_iv"] = model
    return out
