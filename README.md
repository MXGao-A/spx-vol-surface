<div align="center">

# SPX Volatility Surface

**Arbitrage-free SVI construction and stochastic-volatility calibration on real S&P 500 option chains**

[![tests](https://github.com/MXGao-A/spx-vol-surface/actions/workflows/tests.yml/badge.svg)](https://github.com/MXGao-A/spx-vol-surface/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![stack](https://img.shields.io/badge/stack-NumPy%20%C2%B7%20SciPy%20%C2%B7%20pandas-4B8BBE)
[![license](https://img.shields.io/badge/license-MIT-2ea44f)](LICENSE)

<img src="figures/hero.png" alt="Fitted SPX implied-volatility surface and smile term structure" width="100%">

</div>

An end-to-end pipeline that turns raw end-of-day SPX option quotes into a clean, arbitrage-free implied-volatility surface, calibrates Heston and SABR to it, derives surface Greeks, and recalibrates every day for 103 trading days (2026-06-10 → 2026-11-04).

## At a glance

| | Result |
|---|---|
| **Data** | ~30,000 listed SPX/SPXW contracts per day, 103 trading days; 1,616 OTM quotes across 13 expiries on the deep-dive day |
| **Arbitrage-free SVI surface** | **0.29** vol-pt RMSE in-sample, **0.30** on held-out strikes (cubic spline: 0.58); 99.3% of quotes within 1 vol pt |
| **Static arbitrage** | No butterfly or calendar arbitrage on the full strike grid; 95 of 103 days fully arbitrage-free |
| **Heston via Carr–Madan FFT** | **0.89** vol-pt RMSE (0.23–0.60 beyond 3 months); FFT within 0.004 vol pts of quadrature and ~5,000× faster |
| **Daily recalibration** | Heston ρ = **−0.67 ± 0.04** over 103 days, 0.99-correlated with the SSVI ρ; 1.3 s per day warm-started |
| **Implied forwards** | Forward and discount curve extracted from the chain itself by robust put-call parity; Black-76 IVs match the vendor's to 0.24 ± 0.41 vol pts |

Every number in this README is written by [`scripts/run_surface.py`](scripts/run_surface.py) into [`results/surface_2026-11-04.json`](results/surface_2026-11-04.json) or by [`scripts/run_daily.py`](scripts/run_daily.py) into [`results/daily_recalibration.csv`](results/daily_recalibration.csv).

## Pipeline

<p align="center"><img src="figures/pipeline.svg" alt="Pipeline: raw chain, forwards, implied vols, SSVI prior, arbitrage-free SVI, then Heston/SABR calibration, daily recalibration and Greeks" width="100%"></p>

## Contents

- [Quick start](#quick-start)
- [What real data forced me to deal with](#what-real-data-forced-me-to-deal-with)
- [Surface construction](#surface-construction)
- [Heston calibration](#heston-calibration)
- [Greeks from the fitted surface](#greeks-from-the-fitted-surface)
- [Daily recalibration](#daily-recalibration)
- [Design notes](#design-notes)
- [Repository layout](#repository-layout)
- [References](#references)

## Quick start

```bash
git clone https://github.com/MXGao-A/spx-vol-surface.git && cd spx-vol-surface
pip install -r requirements.txt

python -m pytest -q tests/           # unit tests against closed forms and synthetic data
python scripts/demo_synthetic.py     # full fitting stack on a synthetic surface, ~5 s, no data needed
```

For a guided tour of the whole pipeline — what each step does and why — read [`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb). It is committed with its outputs, so it reads without the licensed data.

The demo generates a surface from a Heston model with known parameters, adds 0.10 vol pts of quote noise, fits the arbitrage-free SVI surface, and calibrates Heston back:

```text
synthetic surface: 246 quotes, 6 maturities, noise 0.10 vol pts
SVI surface:  RMSE 0.109 vol pts | butterfly-free True | calendar-free True
Heston fit:   RMSE 0.087 vol pts
   param      true  calibrated     error
      v0    0.0250      0.0248   -0.0002
   kappa    3.0000      3.0629   +0.0629
   theta    0.0450      0.0448   -0.0002
   sigma    0.9000      0.9070   +0.0070
     rho   -0.6500     -0.6483   +0.0017
```

> [!NOTE]
> The raw option-chain snapshots are licensed vendor data and are not redistributed. All derived results and figures are in the repo, and [`data/README.md`](data/README.md) documents the expected CSV schema for re-running `scripts/run_surface.py` and `scripts/run_daily.py` on your own data.

## What real data forced me to deal with

**Quotes at one strike are not synchronous.** With end-of-day quotes, put-call parity on mids gives per-strike forwards that scatter by ≈ 7 index points (0.09% of spot) across the six strikes nearest the money, and the parity *slope* — the discount factor — is unusable slice by slice at short maturities. The fix:

- **Discount rate:** a Theil–Sen estimate pooled over slices with T ≥ 0.25y, smoothed with a 21-day rolling median.
- **Forward per expiry:** the median of per-strike parity forwards nearest the money, where C − P ≈ 0 and the estimate barely depends on the discount factor.

**The option-implied rate is not SOFR.** It averages 4.97% over the sample against 4.11% implied by the Dec-26 CME SOFR future — a stable ≈ 87 bp spread, consistent with SPX forwards carrying a funding premium. The chain-implied curve is used for discounting; SOFR is the sanity check.

<p align="center"><img src="figures/rate_check.png" alt="Option-implied discount rate versus SOFR futures" width="70%"></p>

**Vendor IVs are a check, not an input.** My Black-76 implied vols agree with the vendor column to 0.24 ± 0.41 vol pts (correlation 0.998); the offset comes from the vendor's different forward and rate convention.

**Some days are arbitrageable in the data itself.** On 8 of 103 days stale long-dated quotes violate calendar or butterfly conditions before any model is fitted. The fitter flags those days instead of hiding them.

## Surface construction

Each expiry is a raw-SVI slice in total implied variance $w = \sigma^2 T$ as a function of log-moneyness $k = \ln(K/F)$:

```math
w(k) = a + b\left[\rho\,(k-m) + \sqrt{(k-m)^2 + \sigma^2}\,\right]
```

1. **SSVI prior** (Gatheral–Jacquier, power-law $\varphi$). ATM total variance $\theta_T$ comes from a local quadratic fit per expiry; a single $(\rho, \eta, \gamma)$ is then fitted to all quotes with the no-arbitrage conditions as penalties. Arbitrage-free by construction, 0.12 s.
2. **Raw SVI per slice**, initialised from the SSVI-equivalent slice. Stage 1 is a bounded least-squares fit in vol space with a small ridge toward the SSVI slice and Lee's moment bound on the wing slopes. It is accepted only if the slice is free of butterfly arbitrage, $g(k) \ge 0$, and sits above the previous maturity, $w_T(k) \ge w_{T-1}(k)$, on $k \in [-0.55, 0.40]$.
3. **Constrained fallback.** If stage 1 fails either test, a quasi-explicit (Zeliade) fit takes over: for fixed $(m, \sigma)$ the model is linear in $(a, b\sigma\rho, b\sigma)$, so the calendar condition becomes a set of *linear* inequality constraints, with $g(k)$ kept as a penalty.
4. **Across maturities**, total variance is interpolated linearly at fixed $k$, which preserves calendar monotonicity.

### Fit quality — 2026-11-04, 1,616 quotes, 13 expiries

| Model | Parameters | RMSE (vol pts) | Notes |
|---|---|---|---|
| **Arbitrage-free SVI** | 5 per slice | **0.287** | MAE 0.20; butterfly- and calendar-free on the whole grid; fitted in 0.06 s |
| SABR (β = 1) | 3 per slice | 0.427 | no cross-maturity constraint |
| SSVI | 3 global + θ_T | 0.782 | a single ρ cannot match the short-end skew |
| Heston | 5 global | 0.891 | see [below](#heston-calibration) |

### Out-of-sample: every third strike held out

| Interpolator | Test RMSE (vol pts) |
|---|---|
| **SVI (this fit)** | **0.303** — train 0.287, no over-fitting |
| Cubic spline through training mids | 0.581 |
| Weighted quadratic in k | 0.603 |
| SSVI | 0.769 |

SVI halves the out-of-sample error of a spline while adding static no-arbitrage guarantees a spline cannot give. The ridge toward SSVI (λ = 10⁻³) was chosen on this hold-out: smaller values fit marginally better in-sample but produce wing parameters that break calendar monotonicity; larger values under-fit the front end.

<p align="center"><img src="figures/smiles_2026-11-04.png" alt="Market smiles against SVI and Heston fits for all 13 expiries" width="100%"></p>

<details>
<summary><b>Per-slice detail</b></summary>

<br>

Per-slice SVI RMSE runs from 0.46 vol pts at 16 days (337 quotes, skew of 7.9 vol pts over ±5% moneyness) down to 0.12–0.18 vol pts beyond 3 months. The grey band in each panel is the bid-ask spread in vol terms; black dots are mids.

<p align="center"><img src="figures/surface_2026-11-04.png" alt="Fitted surface with quote locations" width="70%"></p>

</details>

## Heston calibration

**Pricer.** Carr–Madan FFT (α = 1.5, N = 4096, η = 0.25, Simpson weights) with cubic interpolation in log-moneyness; characteristic function in the Albrecher "little trap" form to avoid branch-cut problems at long maturities.

**Validation.** Matches an adaptive-quadrature Lewis-integral reference to **< 0.004 vol pts** on all 1,616 quotes (max |ΔC/F| = 2.4·10⁻⁶) and reproduces Black–Scholes as vol-of-vol → 0.

**Speed.** One FFT per maturity prices every strike: **0.014 s** for the surface against 70 s for strike-by-strike Gauss–Legendre (4,000 nodes). A full calibration takes 7 s from three starting points, ≈ 1.3 s warm-started.

| 2026-11-04 | v₀ | κ | θ | σ_v | ρ | RMSE |
|---|---|---|---|---|---|---|
| Calibrated | 0.0200 | 10.25 | 0.0392 | 2.29 | −0.649 | **0.89 vol pts** (MAE 0.59) |

| RMSE by maturity | 16 d | 44 d | 72 d | ≥ 3 months |
|---|---|---|---|---|
| vol pts | 1.63 | 0.73 | 0.57 | **0.23 – 0.60** |

By moneyness: call wing 0.46, near-ATM 0.70, put wing (k < −0.1) 1.34.

The residuals show the familiar signature. A single-factor diffusion cannot generate the 16-day skew (≈ 8 vol pts over ±5% moneyness), so the optimiser pushes κ and σ_v up — the Feller condition 2κθ > σ_v² fails on every one of the 103 days — and still under-shoots the front put wing. This is the standard argument for jumps or a second volatility factor.

<p align="center"><img src="figures/residuals_2026-11-04.png" alt="Model minus market implied vol for SVI, Heston and SABR" width="100%"></p>

## Greeks from the fitted surface

Example book on 2026-11-04 (S = 7,688.6). Deltas are in spot units, vega is per vol point, and vega is bucketed by bumping one SVI slice at a time and re-pricing through the interpolated surface.

| Position | IV | Price | Δ sticky-strike | Δ sticky-moneyness | Vega | Vega by expiry bucket |
|---|---|---|---|---|---|---|
| 3M 95% put | 17.9% | 97.4 | −0.234 | −0.129 | 11.7 | 72 d: 4.3 · 107 d: 7.7 |
| 6M 105% call | 13.9% | 208.5 | 0.415 | 0.519 | 21.0 | 163 d: 8.3 · 198 d: 13.1 |
| 1Y ATM straddle | 17.7% | 1,082.4 | 0.260 | 0.518 | 58.0 | 345 d: 23.8 · 380 d: 35.0 |

The gap between the two deltas (0.10–0.26) is the skew term, vega · ∂σ/∂k / S. Bucket vegas sum to the total within 2%, so bump-and-reprice risk is consistent with the analytic vega.

## Daily recalibration

103 trading days, each with a fresh forward curve, SVI surface and warm-started Heston calibration.

| Metric | Mean | Median | Std | Range / note |
|---|---|---|---|---|
| SVI surface RMSE (vol pts) | **0.26** | 0.23 | 0.12 | 0.14 – 0.87 |
| Fully arbitrage-free SVI surface | **95 / 103 days** | | | 8 days flagged for violations present in the quotes |
| Heston RMSE (vol pts) | **0.56** | 0.54 | 0.12 | 0.40 – 1.06 |
| Heston ρ | −0.667 | −0.667 | **0.039** | −0.75 … −0.56 |
| Heston θ | 0.0468 | 0.0460 | 0.0052 | autocorrelation 0.91 |
| Heston κ | 6.97 | 6.55 | 2.16 | 2.6 – 14.3, weakly identified |
| Heston σ_v | 1.87 | 1.80 | 0.36 | |
| SSVI ρ | −0.561 | −0.559 | 0.040 | |

Three cross-checks over the sample:

- Heston ρ and SSVI ρ — two unrelated parameterisations of skew — move together with correlation **0.99**.
- √v₀ tracks 1-month ATM vol with correlation 0.955 (mean gap 0.9 vol pts).
- Daily changes in spot and 1-month ATM vol correlate at −0.81: the leverage effect.

ρ and θ are stable; κ and σ_v are not. That is the identification structure one expects from a surface with about a year of expiries — it pins down the product that sets the short-end skew, not the two parameters separately.

<p align="center"><img src="figures/daily_heston_params.png" alt="Heston parameter paths over 103 trading days" width="100%"></p>

<details>
<summary><b>Term structure, skew and fit quality over time</b></summary>

<br>

<p align="center"><img src="figures/daily_surface_summary.png" alt="Spot, ATM vol term structure and skew over time" width="85%"></p>
<p align="center"><img src="figures/daily_fit_quality.png" alt="SVI and Heston fit error and correlation parameters over time" width="85%"></p>

</details>

## Design notes

<details>
<summary><b>Why make the calendar condition a linear constraint?</b></summary>

<br>

For fixed (m, σ), raw SVI is linear in (a, bσρ, bσ), so "w_T ≥ w_{T−1} on a grid" is a set of linear inequalities that SLSQP satisfies exactly. The butterfly condition g(k) ≥ 0 is not linear and stays a penalty. Treating both as penalties — my first attempt — produced wing parameters that crossed the previous slice outside the quoted range.

</details>

<details>
<summary><b>Why regularise toward SSVI?</b></summary>

<br>

A long-dated slice has only 10–50 quotes, which leaves the five raw-SVI parameters badly identified in the wings. The hold-out shows the ridge costs nothing in-sample at λ = 10⁻³ and keeps ρ_T smooth across the term structure (−0.50 → −0.55) instead of jumping between −0.1 and +0.75.

</details>

<details>
<summary><b>Why vega-weighted price residuals for Heston?</b></summary>

<br>

Implied-vol residuals are undefined when a model price falls below intrinsic, which happens for poor parameter vectors early in the optimisation. (price − market) / vega is a first-order vol error that is always finite and smooth. The reported error is still computed in true implied-vol space.

</details>

<details>
<summary><b>Carr–Madan damping matters more than grid size</b></summary>

<br>

With α = 0.75 the FFT error at 16 days reaches 0.9 vol pts in the put wing; with α between 1.5 and 3 it is of order 10⁻⁴ vol pts. Increasing N does far less than choosing α well.

</details>

<details>
<summary><b>What a desk would do differently</b></summary>

<br>

ρ ≈ −0.67 ± 0.04 and θ ≈ 0.047 ± 0.005 are economically stable, but κ and σ_v wander along a ridge. For hedging one would fix or regularise κ, and add jumps or a second factor before trusting the model at the front end.

</details>

## Repository layout

```text
src/voltools/
  black.py      Black-76 price and Greeks, vectorised implied vol (Newton with bisection safeguard)
  forward.py    parity-implied discount rate (Theil–Sen, rolling median) and per-expiry forwards
  quotes.py     quote filtering, OTM selection, IV inversion, weights
  svi.py        raw SVI, g(k) butterfly test, SSVI, two-stage arbitrage-aware fit, surface object
  heston.py     characteristic function, Carr–Madan FFT, Lewis quadrature, calibration
  sabr.py       Hagan formula and per-slice fit
notebooks/
  walkthrough.ipynb   step-by-step walkthrough of the pipeline, with the reasoning behind each step
scripts/
  demo_synthetic.py   full stack on a synthetic Heston surface — no data needed
  run_surface.py      one-day deep dive  → results/surface_<date>.json, figures
  run_daily.py        daily recalibration → results/daily_recalibration.csv, figures
  make_hero.py        README banner from the fitted parameters
  ingest.py           raw vendor query output → tidy CSV
tests/          9 pytest tests: IV round-trip, SVI parameter recovery, SSVI ↔ raw-SVI identity,
                Heston CF martingale and Black–Scholes limit, FFT vs quadrature, SABR recovery,
                real-data smoke test (skipped when the data is absent)
results/        fitted parameters and errors behind every number above
figures/        all plots
data/           schema of the input CSVs (the licensed data itself is not included)
```

## References

- Gatheral, J. and Jacquier, A. (2014). *Arbitrage-free SVI volatility surfaces.* Quantitative Finance 14(1).
- Zeliade Systems (2009). *Quasi-explicit calibration of Gatheral's SVI model.* White paper.
- Lee, R. (2004). *The moment formula for implied volatility at extreme strikes.* Mathematical Finance 14(3).
- Heston, S. (1993). *A closed-form solution for options with stochastic volatility.* Review of Financial Studies 6(2).
- Carr, P. and Madan, D. (1999). *Option valuation using the fast Fourier transform.* Journal of Computational Finance 2(4).
- Albrecher, H., Mayer, P., Schoutens, W. and Tistaert, J. (2007). *The little Heston trap.* Wilmott Magazine.
- Lewis, A. (2001). *A simple option formula for general jump-diffusion and other exponential Lévy processes.*
- Hagan, P., Kumar, D., Lesniewski, A. and Woodward, D. (2002). *Managing smile risk.* Wilmott Magazine.

## License

[MIT](LICENSE)
