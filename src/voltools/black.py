"""Black-76 (forward-measure Black-Scholes) pricing and implied volatility.

All functions are vectorised over NumPy arrays. Prices are *undiscounted*
(forward prices); multiply by the discount factor D(T) to get spot prices.
"""
import numpy as np
from scipy.special import ndtr

SQRT2PI = np.sqrt(2.0 * np.pi)


def _d1d2(F, K, sigma, T):
    sq = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sq * sq) / sq
    return d1, d1 - sq


def black_price(F, K, sigma, T, is_call):
    """Undiscounted Black-76 price. is_call: bool or array of bool."""
    F, K, sigma, T = map(np.asarray, (F, K, sigma, T))
    d1, d2 = _d1d2(F, K, np.maximum(sigma, 1e-12), T)
    call = F * ndtr(d1) - K * ndtr(d2)
    put = K * ndtr(-d2) - F * ndtr(-d1)
    return np.where(is_call, call, put)


def black_vega(F, K, sigma, T):
    d1, _ = _d1d2(F, K, np.maximum(sigma, 1e-12), T)
    return F * np.exp(-0.5 * d1 * d1) / SQRT2PI * np.sqrt(T)


def black_delta(F, K, sigma, T, is_call):
    d1, _ = _d1d2(F, K, sigma, T)
    return np.where(is_call, ndtr(d1), ndtr(d1) - 1.0)


def black_gamma(F, K, sigma, T):
    d1, _ = _d1d2(F, K, sigma, T)
    return np.exp(-0.5 * d1 * d1) / SQRT2PI / (F * sigma * np.sqrt(T))


def implied_vol(price, F, K, T, is_call, tol=1e-10, max_iter=100):
    """Vectorised implied volatility: Newton steps on total variance with a
    bisection safeguard. Returns NaN where the price violates no-arbitrage
    bounds (below intrinsic or above F / K)."""
    price, F, K, T = map(lambda a: np.asarray(a, dtype=float), (price, F, K, T))
    is_call = np.asarray(is_call, dtype=bool)
    intrinsic = np.where(is_call, np.maximum(F - K, 0.0), np.maximum(K - F, 0.0))
    upper = np.where(is_call, F, K)
    valid = (price > intrinsic + 1e-12) & (price < upper)
    lo = np.full(price.shape, 1e-4)
    hi = np.full(price.shape, 5.0)
    # initial guess: Brenner-Subrahmanyam on the OTM price
    sigma = np.clip(np.sqrt(2.0 * np.pi / T) * price / F, 0.05, 2.0)
    for _ in range(max_iter):
        p = black_price(F, K, sigma, T, is_call)
        v = black_vega(F, K, sigma, T)
        diff = p - price
        # update bracket
        hi = np.where(diff > 0, np.minimum(hi, sigma), hi)
        lo = np.where(diff < 0, np.maximum(lo, sigma), lo)
        newton = sigma - diff / np.maximum(v, 1e-14)
        ok = (newton > lo) & (newton < hi) & np.isfinite(newton)
        sigma = np.where(ok, newton, 0.5 * (lo + hi))
        if np.all(np.abs(diff[valid]) < tol):
            break
    sigma = np.where(valid, sigma, np.nan)
    return sigma
