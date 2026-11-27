# Data

The option-chain snapshots used in this project come from a commercial data vendor and are
**not redistributed here**. Everything derived from them — fitted parameters, errors, daily
calibration history and all figures — is in [`results/`](../results) and [`figures/`](../figures),
and `scripts/demo_synthetic.py` exercises the full fitting stack without any market data.

To re-run the real-data pipeline, place CSVs with the schemas below in this folder.

### `spx_chain_<date>_full.csv`, `spx_daily_chain.csv`, `spx_atm_both_sides.csv`

One row per option contract per trading day.

| column | type | meaning |
|---|---|---|
| `date` | `YYYY-MM-DD` | trading day of the end-of-day snapshot |
| `root` | str | `SPX` (monthly, AM-settled) or `SPXW` (weekly, PM-settled) |
| `spot` | float | index close |
| `expiry_days` | int | calendar days to expiration |
| `put_call` | `C` / `P` | option type |
| `strike` | float | strike |
| `bid`, `ask`, `mid` | float | end-of-day quote, `mid = (bid + ask) / 2` |
| `iv_vendor` | float | vendor implied vol (decimal), used only as a cross-check |
| `oi` | int | open interest |

* `spx_chain_<date>_full.csv` — one day, all strikes within 80–115% of spot with OI ≥ 100 (deep-dive surface).
* `spx_daily_chain.csv` — every trading day, OTM side only, strikes on a 25-point grid (daily recalibration).
* `spx_atm_both_sides.csv` — every trading day, calls **and** puts within ±5% of spot (put-call-parity forwards and rates).

### `sofr_sr3z6_daily_close.csv`

| column | type | meaning |
|---|---|---|
| `date` | `YYYY-MM-DD` | trading day |
| `close` | float | daily close of the Dec-2026 CME 3-month SOFR future (rate = 100 − price) |
