"""SABR (Hagan et al. 2002) lognormal implied-vol approximation and per-slice calibration."""
import numpy as np
from scipy.optimize import least_squares


def sabr_iv(F, K, T, alpha, beta, rho, nu):
    F, K = np.asarray(F, float), np.asarray(K, float)
    logFK = np.log(F / K)
    FK = (F * K) ** ((1 - beta) / 2)
    z = nu / alpha * FK * logFK
    x = np.log((np.sqrt(1 - 2 * rho * z + z * z) + z - rho) / (1 - rho))
    zx = np.where(np.abs(z) < 1e-7, 1.0, z / np.where(np.abs(x) < 1e-12, 1e-12, x))
    A = alpha / (FK * (1 + (1 - beta) ** 2 / 24 * logFK ** 2 + (1 - beta) ** 4 / 1920 * logFK ** 4))
    B = 1 + ((1 - beta) ** 2 / 24 * alpha ** 2 / FK ** 2 + 0.25 * rho * beta * nu * alpha / FK + (2 - 3 * rho * rho) / 24 * nu * nu) * T
    return A * zx * B


def fit_sabr_slice(k, iv, T, weights=None, beta=1.0):
    """Calibrate (alpha, rho, nu) for fixed beta on one expiry; k = log(K/F)."""
    K = np.exp(np.asarray(k, float)); F = 1.0
    wt = np.ones_like(K) if weights is None else np.asarray(weights, float)
    sw = np.sqrt(wt / wt.mean())
    atm = iv[np.argmin(np.abs(k))]

    def resid(x):
        return sw * (sabr_iv(F, K, T, x[0], beta, x[1], x[2]) - iv)

    best = None
    for x0 in [(atm, -0.5, 1.0), (atm, -0.8, 2.0), (atm, -0.2, 0.5)]:
        res = least_squares(resid, x0, bounds=([1e-4, -0.999, 1e-4], [5.0, 0.999, 20.0]), xtol=1e-12, ftol=1e-12)
        if best is None or res.cost < best.cost:
            best = res
    return best.x
