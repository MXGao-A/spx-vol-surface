"""Turn a raw option chain into a clean set of OTM implied-vol quotes."""
import numpy as np
import pandas as pd

from .black import implied_vol, black_vega, black_delta


def prepare_quotes(chain, fwd, min_mid=0.3, max_rel_spread=0.6, min_T=0.02, k_range=(-0.35, 0.25), min_abs_delta=0.01):
    """Join the chain with per-expiry forwards, keep OTM quotes, invert
    Black-76 on bid / mid / ask and attach vega-based weights.

    Filters (reported in the returned frame's attrs):
      - two-sided quote, mid >= min_mid index points
      - relative spread (ask-bid)/mid <= max_rel_spread
      - OTM relative to the implied forward, log-moneyness in k_range
    """
    f = fwd.set_index(["date", "expiry_days"])[["F", "D", "T", "r", "q"]]
    df = chain.join(f, on=["date", "expiry_days"], how="inner")
    n0 = len(df)
    df = df[(df.bid > 0) & (df.ask > df.bid) & (df.mid >= min_mid) & ((df.ask - df.bid) / df.mid <= max_rel_spread) & (df["T"] >= min_T)]
    n1 = len(df)
    df = df[((df.put_call == "C") & (df.strike >= df.F)) | ((df.put_call == "P") & (df.strike < df.F))].copy()
    df["k"] = np.log(df.strike / df.F)
    df = df[df.k.between(*k_range)]
    n2 = len(df)
    is_call = (df.put_call == "C").values
    for col in ["bid", "mid", "ask"]:
        df["iv_" + col] = implied_vol(df[col].values / df.D.values, df.F.values, df.strike.values, df["T"].values, is_call)
    df = df[df.iv_mid.notna() & df.iv_bid.notna() & df.iv_ask.notna()].copy()
    df["iv"] = df.iv_mid
    df["delta"] = black_delta(df.F.values, df.strike.values, df.iv.values, df["T"].values, (df.put_call == "C").values)
    df = df[np.abs(df.delta) >= min_abs_delta].copy()
    df["iv_spread"] = df.iv_ask - df.iv_bid
    df["vega"] = black_vega(df.F.values, df.strike.values, df.iv.values, df["T"].values)
    # weight: inverse squared vol spread (capped), the usual choice for vol-space fits
    df["weight"] = 1.0 / np.maximum(df.iv_spread, 0.005) ** 2
    df.attrs["filter_counts"] = dict(joined=n0, quoted_and_tight=n1, otm_in_range=n2, inverted_and_delta_ge_1pct=len(df))
    return df


def slice_table(q):
    """Summary per expiry."""
    return q.groupby("expiry_days").agg(T=("T", "first"), F=("F", "first"), n=("k", "size"),
                                         k_min=("k", "min"), k_max=("k", "max"), atm_iv=("iv", lambda s: float(np.nan)))
