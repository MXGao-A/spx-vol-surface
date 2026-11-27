"""Self-contained demo that needs no market data.

1. Generate a synthetic option surface from a Heston model with known parameters
   (prices via Carr-Madan FFT, converted to implied vols, plus quote noise).
2. Fit the SSVI prior and the arbitrage-free SVI surface to it.
3. Calibrate Heston back from the noisy quotes and compare with the truth.

Run:  python scripts/demo_synthetic.py
"""
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from voltools.black import implied_vol  # noqa: E402
from voltools.heston import heston_call_fft, calibrate_heston, PARAM_NAMES  # noqa: E402
from voltools.svi import (fit_svi_slice, svi_iv, SVISurface, atm_total_variance, fit_ssvi,  # noqa: E402
                          ssvi_to_raw)

TRUE = dict(v0=0.025, kappa=3.0, theta=0.045, sigma=0.9, rho=-0.65)
NOISE_VOLPTS = 0.10          # std of quote noise, in vol points
MATURITIES = [30, 60, 91, 182, 273, 365]          # days
rng = np.random.default_rng(7)

# ---------------------------------------------------------------- 1. synthetic quotes
rows = []
x_true = [TRUE[n] for n in PARAM_NAMES]
for days in MATURITIES:
    T = days / 365.0
    sd = 0.20 * np.sqrt(T)                         # ~one standard deviation of log-returns
    k = np.linspace(-3.0 * sd, 1.5 * sd, 41)       # quoted range: 3 sd of puts, 1.5 sd of calls
    call = heston_call_fft(k, T, x_true)           # undiscounted, forward-normalised (F = 1)
    K = np.exp(k)
    is_call = k >= 0
    price = np.where(is_call, call, call - 1.0 + K)        # OTM options, put via parity
    iv = implied_vol(price, 1.0, K, T, is_call)
    iv_noisy = iv + rng.normal(0.0, NOISE_VOLPTS / 100.0, size=iv.shape)
    for ki, ivi, c in zip(k, iv_noisy, is_call):
        rows.append(dict(T=T, k=ki, iv=ivi, weight=1.0, put_call="C" if c else "P"))
q = pd.DataFrame(rows).dropna().reset_index(drop=True)
print(f"synthetic surface: {len(q)} quotes, {q['T'].nunique()} maturities, noise {NOISE_VOLPTS:.2f} vol pts")

# ---------------------------------------------------------------- 2. SSVI + arbitrage-free SVI
t0 = time.time()
theta = atm_total_variance(q)
ssvi_p = fit_ssvi(q, theta)
surf, prev, fit = SVISurface(), None, np.full(len(q), np.nan)
for T, g in q.groupby("T"):
    p = fit_svi_slice(g.k.values, g.iv.values, T, weights=g.weight.values, prev_params=prev,
                      init=ssvi_to_raw(theta[T], *ssvi_p))
    fit[q.index.get_indexer(g.index)] = svi_iv(g.k.values, T, p)
    surf.add(T, p); prev = p
arb = surf.arbitrage_report(np.linspace(-0.55, 0.40, 400))
rmse = np.sqrt(np.mean(((fit - q.iv.values) * 100) ** 2))
print(f"SVI surface:  RMSE {rmse:.3f} vol pts | butterfly-free {arb['butterfly_free']} | "
      f"calendar-free {arb['calendar_free']} | {time.time() - t0:.2f}s")

# ---------------------------------------------------------------- 3. Heston calibration
res = calibrate_heston(q, n_starts=3)
print(f"Heston fit:   RMSE {res['rmse']:.3f} vol pts | {res['seconds']:.1f}s")
print(f"{'param':>8} {'true':>9} {'calibrated':>11} {'error':>9}")
for n in PARAM_NAMES:
    print(f"{n:>8} {TRUE[n]:9.4f} {res['params'][n]:11.4f} {res['params'][n] - TRUE[n]:+9.4f}")
