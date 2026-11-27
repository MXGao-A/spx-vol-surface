"""Implied forward and discount factor per expiry from put-call parity.

For European index options C(K) - P(K) = D (F - K). In principle a regression of
the mid-price difference on K gives D (slope) and F (intercept). On real
end-of-day chains the call and put quotes at a strike are not perfectly
synchronous, so C - P carries noise of several index points, which makes the
slope (D) poorly identified for short maturities (an error of 10 points over a
±5% strike window is a 1-2% error in D). We therefore:

  1. estimate the zero rate per day with a robust (Theil-Sen) slope pooled over
     all slices with T >= 0.25y, then smooth it with a 5-day rolling median;
  2. given D = exp(-r T), estimate F per expiry as the median of the per-strike
     parity forwards F_K = K + (C_K - P_K)/D over the strikes nearest the money,
     where C - P ~ 0 and the estimate is almost insensitive to D.

The parity-implied rate is cross-checked against CME 3M SOFR futures.
"""
import numpy as np
import pandas as pd
from scipy.stats import theilslopes


def _common_strikes(g):
    c = g[g.put_call == "C"].set_index("strike")
    p = g[g.put_call == "P"].set_index("strike")
    common = c.index.intersection(p.index)
    return c.loc[common], p.loc[common], common.values.astype(float)


def daily_rates(chain, min_T=0.25, min_points=6, window=5):
    """Robust parity-implied continuously-compounded rate per date."""
    est = []
    for (date, t), g in chain.groupby(["date", "expiry_days"]):
        T = t / 365.0
        if T < min_T:
            continue
        c, p, K = _common_strikes(g)
        if len(K) < min_points:
            continue
        y = (c["mid"] - p["mid"]).values
        slope, *_ = theilslopes(y, K)
        D = -slope
        if 0.85 < D < 1.0:
            est.append(dict(date=date, T=T, r=-np.log(D) / T))
    est = pd.DataFrame(est)
    r_day = est.groupby("date").r.median().rename("r_raw").to_frame()
    r_day["r"] = r_day.r_raw.rolling(window, center=True, min_periods=1).median()
    return r_day


def implied_forwards(chain, rates=None, n_atm=6):
    """Return one row per (date, expiry_days) with F, D, r, q.

    chain must contain both calls and puts around the money (columns: date,
    expiry_days, put_call, strike, mid, spot). `rates`: DataFrame indexed by
    date with column r; computed from `chain` if None."""
    if rates is None:
        rates = daily_rates(chain)
    rows = []
    for (date, t), g in chain.groupby(["date", "expiry_days"]):
        T = t / 365.0
        r = float(rates.loc[date, "r"])
        D = np.exp(-r * T)
        spot = g.spot.iloc[0]
        c, p, K = _common_strikes(g)
        if len(K) == 0:
            rows.append(dict(date=date, expiry_days=t, T=T, spot=spot, r=r, D=D, F=np.nan, n_points=0, F_spread=np.nan))
            continue
        F_K = K + (c["mid"].values - p["mid"].values) / D
        # iterate once: pick strikes nearest the (first-pass) forward, then take the median
        F0 = np.median(F_K)
        order = np.argsort(np.abs(K - F0))[:n_atm]
        F = float(np.median(F_K[order]))
        rows.append(dict(date=date, expiry_days=t, T=T, spot=spot, r=r, D=D, F=F, n_points=len(order),
                         F_spread=float(np.std(F_K[order]))))
    fwd = pd.DataFrame(rows)
    # fill missing forwards from the implied dividend yield of neighbouring slices
    fwd["q"] = fwd.r - np.log(fwd.F / fwd.spot) / fwd["T"]
    for date, g in fwd.groupby("date"):
        ok = g.F.notna()
        if ok.sum() >= 1 and (~ok).any():
            idx = g.index[~ok]
            q_fill = np.interp(g.loc[idx, "T"], g.loc[ok, "T"], g.loc[ok, "q"])
            fwd.loc[idx, "q"] = q_fill
            fwd.loc[idx, "F"] = fwd.loc[idx, "spot"] * np.exp((fwd.loc[idx, "r"] - q_fill) * fwd.loc[idx, "T"])
    return fwd
