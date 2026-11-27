"""End-to-end surface build on one trading day of real SPX option quotes.

Produces results/surface_<date>.json and figures/*.png. Every number quoted in
the README comes from this script or scripts/run_daily.py.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from voltools.forward import implied_forwards, daily_rates  # noqa: E402
from voltools.quotes import prepare_quotes  # noqa: E402
from voltools.svi import (fit_svi_slice, svi_iv, SVISurface, atm_total_variance, fit_ssvi, ssvi_w,  # noqa: E402
                          ssvi_to_raw, ssvi_arbitrage_free, svi_w)
from voltools.heston import calibrate_heston, heston_call_fft, heston_call_quadrature, heston_iv  # noqa: E402
from voltools.sabr import fit_sabr_slice, sabr_iv  # noqa: E402
from voltools.black import black_price, black_delta, black_gamma, black_vega  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DATE = sys.argv[1] if len(sys.argv) > 1 else "2026-11-04"
DATA, FIG, RES = (os.path.join(ROOT, d) for d in ("data", "figures", "results"))
if not os.path.exists(os.path.join(DATA, "spx_atm_both_sides.csv")):
    sys.exit("Option-chain CSVs not found in data/. The licensed vendor data is not distributed with this repo;\n"
             "see data/README.md for the expected schema, or run scripts/demo_synthetic.py (needs no data).")
os.makedirs(FIG, exist_ok=True); os.makedirs(RES, exist_ok=True)
R = {"date": DATE}


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ 1. data
atm = pd.read_csv(os.path.join(DATA, "spx_atm_both_sides.csv"))
sofr = pd.read_csv(os.path.join(DATA, "sofr_sr3z6_daily_close.csv"), index_col="date")
sofr_rate = pd.DataFrame({"sofr": (100.0 - sofr.close) / 100.0})
rates = daily_rates(atm, window=21)          # option-implied financing rate, 21-day rolling median
fwd = implied_forwards(atm, rates)
full = pd.read_csv(os.path.join(DATA, f"spx_chain_{DATE}_full.csv"))
q = prepare_quotes(full, fwd).reset_index(drop=True)
R["data"] = dict(filter_counts=q.attrs["filter_counts"], n_expiries=int(q["T"].nunique()), n_quotes=int(len(q)),
                 spot=float(q.spot.iloc[0]), T_range=[float(q["T"].min()), float(q["T"].max())])
log("quotes:", R["data"])

# vendor-IV cross-check
d_iv = (q.iv - q.iv_vendor) * 100
R["vendor_iv_check"] = dict(mean_diff_volpts=float(d_iv.mean()), std_diff_volpts=float(d_iv.std()), corr=float(np.corrcoef(q.iv, q.iv_vendor)[0, 1]))
log("vendor IV diff:", R["vendor_iv_check"])

# parity-implied rate vs SOFR futures (whole sample)
j = rates.join(sofr_rate)
R["rate_check"] = dict(parity_rate_mean=float(j.r.mean()), parity_rate_daily_std=float(j.r_raw.std()), sofr_mean=float(j.sofr.mean()),
                       mean_spread_bp=float((j.r - j.sofr).mean() * 1e4), n_days=int(len(j)))
f_day = fwd[fwd.date == DATE]
R["forwards"] = dict(implied_div_yield_mean=float(f_day.q.mean()), per_strike_forward_dispersion_pts_mean=float(f_day.F_spread.mean()),
                     per_strike_forward_dispersion_pct=float((f_day.F_spread / f_day.F).mean() * 100))
log("rates:", R["rate_check"], "forwards:", R["forwards"])

# ------------------------------------------------------------------ 2. SSVI + SVI
t0 = time.time()
theta = atm_total_variance(q)
ssvi_p = fit_ssvi(q, theta)
t_ssvi = time.time() - t0
theta_arr = np.array([theta[t] for t in q["T"]])
ssvi_fit = np.sqrt(ssvi_w(q.k.values, theta_arr, *ssvi_p) / q["T"].values)
R["ssvi"] = dict(rho=float(ssvi_p[0]), eta=float(ssvi_p[1]), gamma=float(ssvi_p[2]), rmse_volpts=float(np.sqrt(np.mean(((ssvi_fit - q.iv) * 100) ** 2))),
                 arbitrage_free=ssvi_arbitrage_free(list(theta.values()), *ssvi_p), seconds=t_ssvi)

t0 = time.time()
surf = SVISurface(); prev = None; svi_rows = []; svi_fit = np.full(len(q), np.nan)
for T, g in q.groupby("T"):
    init = ssvi_to_raw(theta[T], *ssvi_p)
    p = fit_svi_slice(g.k.values, g.iv.values, T, weights=g.weight.values, prev_params=prev, init=init)
    fit = svi_iv(g.k.values, T, p); svi_fit[q.index.get_indexer(g.index)] = fit
    err = (fit - g.iv.values) * 100
    svi_rows.append(dict(T=float(T), n=int(len(g)), rmse=float(np.sqrt(np.mean(err ** 2))), max_abs=float(np.abs(err).max()),
                         inside_bid_ask=float(np.mean((fit >= g.iv_bid.values) & (fit <= g.iv_ask.values))), params=p.tolist(),
                         atm_iv=float(svi_iv(0.0, T, p)), skew_25d=float(svi_iv(-0.05, T, p) - svi_iv(0.05, T, p))))
    surf.add(T, p); prev = p
t_svi = time.time() - t0
arb = surf.arbitrage_report(np.linspace(-0.55, 0.4, 400))
svi_err = (svi_fit - q.iv.values) * 100
R["svi"] = dict(rmse_volpts=float(np.sqrt(np.mean(svi_err ** 2))), mae_volpts=float(np.mean(np.abs(svi_err))),
                inside_bid_ask=float(np.mean((svi_fit >= q.iv_bid.values) & (svi_fit <= q.iv_ask.values))),
                within_1volpt=float(np.mean(np.abs(svi_err) < 1.0)), seconds=t_svi, slices=svi_rows,
                butterfly_free=arb["butterfly_free"], calendar_free=arb["calendar_free"], min_g=arb["min_g"], min_calendar=arb["min_calendar"])
log(f"SSVI rmse={R['ssvi']['rmse_volpts']:.3f}  SVI rmse={R['svi']['rmse_volpts']:.3f} arb-free={arb['butterfly_free'] and arb['calendar_free']} t={t_svi:.2f}s")

# ---------------------------------------------- 3. hold-out comparison with baselines
tr_e, te_e, sp_e, poly_e, ssvi_e = [], [], [], [], []
prev = None
for T, g in q.groupby("T"):
    g = g.sort_values("k"); idx = np.arange(len(g)); te = (idx % 3 == 1); tr = ~te
    init = ssvi_to_raw(theta[T], *ssvi_p)
    p = fit_svi_slice(g.k.values[tr], g.iv.values[tr], T, weights=g.weight.values[tr], prev_params=prev, init=init); prev = p
    tr_e.append((svi_iv(g.k.values[tr], T, p) - g.iv.values[tr]) * 100)
    te_e.append((svi_iv(g.k.values[te], T, p) - g.iv.values[te]) * 100)
    kk, ii = np.unique(g.k.values[tr], return_index=True)
    sp_e.append((CubicSpline(kk, g.iv.values[tr][ii])(g.k.values[te]) - g.iv.values[te]) * 100)
    c = np.polyfit(g.k.values[tr], g.iv.values[tr], 2, w=np.sqrt(g.weight.values[tr]))
    poly_e.append((np.polyval(c, g.k.values[te]) - g.iv.values[te]) * 100)
    ssvi_e.append((np.sqrt(ssvi_w(g.k.values[te], theta[T], *ssvi_p) / T) - g.iv.values[te]) * 100)
rm = lambda e: float(np.sqrt(np.mean(np.concatenate(e) ** 2)))  # noqa: E731
R["holdout"] = dict(protocol="every 3rd strike per slice held out", svi_train=rm(tr_e), svi_test=rm(te_e), cubic_spline_test=rm(sp_e),
                    quadratic_poly_test=rm(poly_e), ssvi_test=rm(ssvi_e))
log("holdout:", R["holdout"])

# ------------------------------------------------------------------ 4. Heston
hes = calibrate_heston(q, n_starts=3)
R["heston"] = {k: v for k, v in hes.items() if k not in ("model_iv", "x")}
log("Heston:", hes["params"], "rmse", hes["rmse"], "t", hes["seconds"])
# FFT vs quadrature: accuracy and speed on this surface
t0 = time.time(); fft_prices = {T: heston_call_fft(g.k.values, T, hes["x"]) for T, g in q.groupby("T")}; t_fft = time.time() - t0
t0 = time.time(); quad_prices = {T: heston_call_quadrature(g.k.values, T, hes["x"]) for T, g in q.groupby("T")}; t_quad = time.time() - t0
max_abs = max(np.max(np.abs(fft_prices[T] - quad_prices[T])) for T in fft_prices)      # in units of the forward
iv_q = heston_iv(q, hes["x"], pricer=heston_call_quadrature)
R["heston"]["fft_vs_quadrature"] = dict(fft_seconds=t_fft, quadrature_seconds=t_quad, speedup=t_quad / t_fft,
                                        max_abs_price_diff_over_F=float(max_abs), max_iv_diff_volpts=float(np.nanmax(np.abs(iv_q - hes["model_iv"])) * 100))
log("FFT vs quad:", R["heston"]["fft_vs_quadrature"])

# ------------------------------------------------------------------ 5. SABR per slice
sabr_rows = []; sabr_fit = np.full(len(q), np.nan)
for T, g in q.groupby("T"):
    x = fit_sabr_slice(g.k.values, g.iv.values, T, g.weight.values, beta=1.0)
    fit = sabr_iv(1.0, np.exp(g.k.values), T, x[0], 1.0, x[1], x[2]); sabr_fit[q.index.get_indexer(g.index)] = fit
    err = (fit - g.iv.values) * 100
    sabr_rows.append(dict(T=float(T), rmse=float(np.sqrt(np.mean(err ** 2))), alpha=float(x[0]), rho=float(x[1]), nu=float(x[2])))
sabr_err = (sabr_fit - q.iv.values) * 100
R["sabr"] = dict(beta=1.0, rmse_volpts=float(np.sqrt(np.mean(sabr_err ** 2))), slices=sabr_rows)
log("SABR rmse", R["sabr"]["rmse_volpts"])

# ------------------------------------------------------------------ 6. Greeks & vega buckets from the SVI surface
S = float(q.spot.iloc[0])
fd = f_day.set_index("T")
book = [dict(name="3M 95% put", T=0.25, m=0.95, call=False, qty=1.0),
        dict(name="6M 105% call", T=0.5, m=1.05, call=True, qty=1.0),
        dict(name="1Y ATM straddle", T=1.0, m=1.00, call=None, qty=1.0)]
Ts_f, Fs, Ds = fd.index.values, fd.F.values, fd.D.values
greeks = []
for b in book:
    T = b["T"]; F = float(np.interp(T, Ts_f, Fs)); D = float(np.interp(T, Ts_f, Ds)); K = b["m"] * S
    legs = [True, False] if b["call"] is None else [b["call"]]
    k = np.log(K / F); sig = float(surf.iv(k, T))
    h = 1e-4
    dsig_dk = float((surf.iv(k + h, T) - surf.iv(k - h, T)) / (2 * h))
    price = sum(D * float(black_price(F, K, sig, T, c)) for c in legs)
    delta_bs = sum(float(black_delta(F, K, sig, T, c)) * F / S for c in legs)   # dP/dS with F = S e^{(r-q)T}
    vega = sum(float(black_vega(F, K, sig, T)) * D for c in legs) / 100.0          # per 1 vol point
    gamma = sum(float(black_gamma(F, K, sig, T)) * (F / S) ** 2 * D for c in legs)
    # sticky-moneyness (sticky-delta) delta: sigma depends on k = log(K/F); dk/dS = -1/S
    delta_sm = delta_bs + vega * 100 * (-dsig_dk / S)
    # vega by expiry bucket: bump SVI slice i by +1 vol point (in total variance), reprice via surface interpolation
    buckets = {}
    for i, Ti in enumerate(surf.T):
        bumped = SVISurface(); bumped.T = list(surf.T); bumped.params = [pp.copy() for pp in surf.params]
        base_iv = svi_iv(k, Ti, surf.params[i]); new_w = (base_iv + 0.01) ** 2 * Ti
        bumped.params[i] = bumped.params[i].copy(); bumped.params[i][0] += new_w - svi_w(k, surf.params[i])   # shift a
        sig_b = float(bumped.iv(k, T))
        pb = sum(D * float(black_price(F, K, sig_b, T, c)) for c in legs)
        if abs(pb - price) > 1e-9:
            buckets[f"{Ti:.3f}"] = pb - price
    greeks.append(dict(name=b["name"], K=K, T=T, iv=sig, price=price, delta_sticky_strike=delta_bs, delta_sticky_moneyness=delta_sm,
                       gamma=gamma, vega_per_volpt=vega, vega_buckets=buckets, skew_dsigma_dk=dsig_dk))
R["greeks"] = greeks
for g_ in greeks:
    log(g_["name"], f"iv={g_['iv']:.4f} price={g_['price']:.2f} delta_ss={g_['delta_sticky_strike']:.3f} delta_sm={g_['delta_sticky_moneyness']:.3f} vega={g_['vega_per_volpt']:.2f} buckets={ {k: round(v, 2) for k, v in g_['vega_buckets'].items()} }")

# ------------------------------------------------------------------ 7. figures
Ts = sorted(q["T"].unique())
ncol = 4; nrow = int(np.ceil(len(Ts) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3 * nrow), sharex=True)
for ax, T in zip(axes.flat, Ts):
    g = q[q["T"] == T].sort_values("k")
    ax.fill_between(g.k, g.iv_bid * 100, g.iv_ask * 100, color="0.8", label="bid-ask")
    ax.plot(g.k, g.iv * 100, "k.", ms=3, label="mid")
    kk = np.linspace(g.k.min(), g.k.max(), 200)
    ax.plot(kk, surf.iv(kk, T) * 100, "C0-", lw=1.5, label="SVI")
    ax.plot(g.k, hes["model_iv"][q.index.get_indexer(g.index)] * 100, "C3--", lw=1, label="Heston")
    ax.set_title(f"T = {T:.3f}y ({int(round(T*365))}d), F = {g.F.iloc[0]:.0f}", fontsize=9)
    ax.grid(alpha=0.3)
for ax in axes.flat[len(Ts):]:
    ax.axis("off")
axes.flat[0].legend(fontsize=7)
fig.supxlabel("log-moneyness k = ln(K/F)"); fig.supylabel("implied vol (%)")
fig.suptitle(f"SPX implied-vol smiles {DATE}: market vs arbitrage-free SVI vs Heston", y=1.0)
fig.tight_layout(); fig.savefig(os.path.join(FIG, f"smiles_{DATE}.png"), dpi=140); plt.close(fig)

# surface heatmap
kk = np.linspace(-0.3, 0.15, 90); TT = np.linspace(Ts[0], Ts[-1], 60)
Z = np.array([[surf.iv(k_, T_) * 100 for k_ in kk] for T_ in TT])
fig, ax = plt.subplots(figsize=(7, 4.5))
cs = ax.contourf(kk, TT, Z, levels=30, cmap="viridis"); fig.colorbar(cs, label="implied vol (%)")
ax.scatter(q.k, q["T"], s=2, c="w", alpha=0.4, label="quotes")
ax.set_xlabel("log-moneyness k"); ax.set_ylabel("maturity (years)"); ax.set_title(f"Arbitrage-free SVI surface, SPX {DATE}"); ax.legend(loc="upper right", fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, f"surface_{DATE}.png"), dpi=140); plt.close(fig)

# residuals by model
fig, ax = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
for a, (name, e) in zip(ax, [("SVI", svi_err), ("Heston", (hes["model_iv"] - q.iv.values) * 100), ("SABR (per slice)", sabr_err)]):
    sc = a.scatter(q.k, e, c=q["T"], s=6, cmap="plasma"); a.axhline(0, color="k", lw=0.8)
    a.set_title(f"{name}: RMSE {np.sqrt(np.nanmean(e**2)):.2f} vol pts"); a.set_xlabel("k"); a.grid(alpha=0.3)
ax[0].set_ylabel("model − market IV (vol pts)"); fig.colorbar(sc, ax=ax, label="T (years)")
fig.savefig(os.path.join(FIG, f"residuals_{DATE}.png"), dpi=140, bbox_inches="tight"); plt.close(fig)

# rate check
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(pd.to_datetime(j.index), j.r_raw * 100, ".", ms=3, color="0.6", label="put-call-parity implied (daily, raw)")
ax.plot(pd.to_datetime(j.index), j.r * 100, "C0-", label="parity implied (21d median) — used for discounting")
ax.plot(pd.to_datetime(j.index), j.sofr * 100, "C3-", label="CME 3M SOFR future (Dec-26) implied")
ax.set_ylabel("rate (%)"); ax.legend(fontsize=8); ax.grid(alpha=0.3); ax.set_title("Discount rate: option-implied vs SOFR futures")
fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(os.path.join(FIG, "rate_check.png"), dpi=140); plt.close(fig)

with open(os.path.join(RES, f"surface_{DATE}.json"), "w") as fh:
    json.dump(R, fh, indent=2, default=float)
log("saved", os.path.join(RES, f"surface_{DATE}.json"))
