"""Daily recalibration over every trading day in data/spx_daily_chain.csv:
implied forwards -> OTM quotes -> SSVI + arbitrage-free SVI surface -> Heston (warm-started).
Writes results/daily_recalibration.csv and figures/daily_*.png.
"""
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from voltools.forward import implied_forwards, daily_rates  # noqa: E402
from voltools.quotes import prepare_quotes  # noqa: E402
from voltools.svi import fit_svi_slice, svi_iv, SVISurface, atm_total_variance, fit_ssvi, ssvi_to_raw  # noqa: E402
from voltools.heston import calibrate_heston  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DATA, FIG, RES = (os.path.join(ROOT, d) for d in ("data", "figures", "results"))
if not os.path.exists(os.path.join(DATA, "spx_atm_both_sides.csv")):
    sys.exit("Option-chain CSVs not found in data/. The licensed vendor data is not distributed with this repo;\n"
             "see data/README.md for the expected schema, or run scripts/demo_synthetic.py (needs no data).")
os.makedirs(RES, exist_ok=True)

atm = pd.read_csv(os.path.join(DATA, "spx_atm_both_sides.csv"))
rates = daily_rates(atm, window=21)
fwd = implied_forwards(atm, rates)
chain = pd.read_csv(os.path.join(DATA, "spx_daily_chain.csv"))
dates = sorted(chain.date.unique())
rows = []
prev_heston = None
t_start = time.time()
for i, date in enumerate(dates):
    q = prepare_quotes(chain[chain.date == date], fwd[fwd.date == date]).reset_index(drop=True)
    if q["T"].nunique() < 5 or len(q) < 100:
        continue
    t0 = time.time()
    theta = atm_total_variance(q)
    ssvi_p = fit_ssvi(q, theta, n_starts=3)
    surf = SVISurface(); prev = None; fit = np.full(len(q), np.nan)
    for T, g in q.groupby("T"):
        p = fit_svi_slice(g.k.values, g.iv.values, T, weights=g.weight.values, prev_params=prev, init=ssvi_to_raw(theta[T], *ssvi_p))
        fit[q.index.get_indexer(g.index)] = svi_iv(g.k.values, T, p); surf.add(T, p); prev = p
    t_svi = time.time() - t0
    arb = surf.arbitrage_report(np.linspace(-0.55, 0.4, 400))
    svi_err = (fit - q.iv.values) * 100
    hes = calibrate_heston(q, x0=prev_heston, n_starts=1 if prev_heston is not None else 3)
    if prev_heston is not None and hes["rmse"] > 1.5:            # escape a stale local minimum
        hes2 = calibrate_heston(q, n_starts=3)
        if hes2["rmse"] < hes["rmse"]:
            hes = hes2
    prev_heston = hes["x"]
    Tq = np.array(surf.T)
    row = dict(date=date, spot=float(q.spot.iloc[0]), n_quotes=len(q), n_expiries=int(q["T"].nunique()), r=float(rates.loc[date, "r"]),
               svi_rmse=float(np.sqrt(np.mean(svi_err ** 2))), svi_inside_bidask=float(np.mean((fit >= q.iv_bid.values) & (fit <= q.iv_ask.values))),
               svi_butterfly_free=arb["butterfly_free"], svi_calendar_free=arb["calendar_free"], svi_seconds=t_svi,
               ssvi_rho=ssvi_p[0], ssvi_eta=ssvi_p[1], ssvi_gamma=ssvi_p[2],
               atm_iv_1m=float(surf.iv(0.0, 1 / 12)), atm_iv_3m=float(surf.iv(0.0, 0.25)), atm_iv_1y=float(surf.iv(0.0, 1.0)),
               skew_3m=float(surf.iv(-0.05, 0.25) - surf.iv(0.05, 0.25)), skew_1y=float(surf.iv(-0.1, 1.0) - surf.iv(0.1, 1.0)),
               heston_rmse=hes["rmse"], heston_seconds=hes["seconds"], heston_feller=hes["feller"], **{"heston_" + k: v for k, v in hes["params"].items()})
    rows.append(row)
    print(f"[{i+1}/{len(dates)}] {date} n={len(q)} SVI rmse={row['svi_rmse']:.3f} arb={arb['butterfly_free'] and arb['calendar_free']} "
          f"Heston rmse={hes['rmse']:.3f} ({hes['seconds']:.1f}s) v0={hes['params']['v0']:.4f} kappa={hes['params']['kappa']:.2f} rho={hes['params']['rho']:.3f}", flush=True)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(RES, "daily_recalibration.csv"), index=False)
print("total time", time.time() - t_start)

# ---------------------------------------------------------------- figures
d = pd.to_datetime(df.date)
fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
ax[0].plot(d, df.spot, "k-"); ax[0].set_ylabel("SPX spot")
ax[1].plot(d, df.atm_iv_1m * 100, label="1M ATM"); ax[1].plot(d, df.atm_iv_3m * 100, label="3M ATM"); ax[1].plot(d, df.atm_iv_1y * 100, label="1Y ATM")
ax[1].set_ylabel("ATM IV (%)"); ax[1].legend(fontsize=8)
ax[2].plot(d, df.skew_3m * 100, label="3M skew  σ(k=−5%) − σ(k=+5%)"); ax[2].plot(d, df.skew_1y * 100, label="1Y skew  σ(k=−10%) − σ(k=+10%)")
ax[2].set_ylabel("skew (vol pts)"); ax[2].legend(fontsize=8)
for a in ax: a.grid(alpha=0.3)
fig.suptitle("SPX surface term structure & skew from daily SVI recalibration"); fig.autofmt_xdate(); fig.tight_layout()
fig.savefig(os.path.join(FIG, "daily_surface_summary.png"), dpi=140); plt.close(fig)

fig, ax = plt.subplots(3, 2, figsize=(11, 8), sharex=True)
for a, col, lab in zip(ax.flat, ["heston_v0", "heston_theta", "heston_kappa", "heston_sigma", "heston_rho", "heston_rmse"],
                       ["v0", "theta", "kappa", "sigma (vol of vol)", "rho", "fit RMSE (vol pts)"]):
    a.plot(d, df[col], ".-", ms=3); a.set_title(lab, fontsize=10); a.grid(alpha=0.3)
fig.suptitle("Heston daily recalibration: parameter paths and fit error"); fig.autofmt_xdate(); fig.tight_layout()
fig.savefig(os.path.join(FIG, "daily_heston_params.png"), dpi=140); plt.close(fig)

fig, ax = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
ax[0].plot(d, df.svi_rmse, label="SVI surface"); ax[0].plot(d, df.heston_rmse, label="Heston"); ax[0].set_ylabel("RMSE (vol pts)"); ax[0].legend(fontsize=8)
ax[1].plot(d, df.ssvi_rho, label="SSVI rho"); ax[1].plot(d, df.heston_rho, label="Heston rho"); ax[1].set_ylabel("correlation"); ax[1].legend(fontsize=8)
for a in ax: a.grid(alpha=0.3)
fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(os.path.join(FIG, "daily_fit_quality.png"), dpi=140); plt.close(fig)

print(df[["svi_rmse", "heston_rmse", "heston_v0", "heston_kappa", "heston_theta", "heston_sigma", "heston_rho", "ssvi_rho"]].describe().T)
print("arb-free days:", int((df.svi_butterfly_free & df.svi_calendar_free).sum()), "of", len(df))
