import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from voltools.black import black_price, implied_vol, black_vega  # noqa: E402
from voltools.svi import svi_w, g_function, fit_svi_slice, svi_iv, ssvi_to_raw, ssvi_w, fit_ssvi, atm_total_variance  # noqa: E402
from voltools.heston import heston_cf, heston_call_fft, heston_call_quadrature  # noqa: E402
from voltools.sabr import sabr_iv, fit_sabr_slice  # noqa: E402


def test_implied_vol_roundtrip():
    F, T = 100.0, 0.5
    K = np.array([70, 85, 100, 115, 130], float)
    sig = np.array([0.35, 0.25, 0.18, 0.16, 0.17])
    is_call = K >= F
    price = black_price(F, K, sig, T, is_call)
    iv = implied_vol(price, F, K, T, is_call)
    assert np.allclose(iv, sig, atol=1e-9)


def test_implied_vol_rejects_arbitrage_violations():
    assert np.isnan(implied_vol(np.array([0.0]), 100.0, np.array([110.0]), 1.0, np.array([True]))[0])
    assert np.isnan(implied_vol(np.array([120.0]), 100.0, np.array([110.0]), 1.0, np.array([True]))[0])


def test_svi_g_function_positive_for_known_arbitrage_free_slice():
    p = np.array([0.04, 0.1, -0.4, 0.0, 0.2])     # a, b, rho, m, sigma
    assert g_function(np.linspace(-1, 1, 500), p).min() > 0


def test_svi_fit_recovers_parameters_from_synthetic_slice():
    p_true = np.array([0.005, 0.08, -0.5, 0.02, 0.12]); T = 0.5
    k = np.linspace(-0.3, 0.2, 60)
    iv = np.sqrt(svi_w(k, p_true) / T)
    p = fit_svi_slice(k, iv, T, init=p_true * 1.3, ridge=0.0)
    assert np.max(np.abs(svi_iv(k, T, p) - iv)) < 1e-5


def test_ssvi_to_raw_consistency():
    theta, rho, eta, gamma = 0.03, -0.6, 1.2, 0.4
    k = np.linspace(-0.4, 0.3, 50)
    assert np.allclose(svi_w(k, ssvi_to_raw(theta, rho, eta, gamma)), ssvi_w(k, theta, rho, eta, gamma))


def test_heston_cf_is_martingale_and_reduces_to_bs():
    assert abs(heston_cf(-1j, 1.0, 0.04, 1.5, 0.04, 0.5, -0.7) - 1.0) < 1e-10
    k = np.log(np.array([0.9, 1.0, 1.1]))
    c = heston_call_fft(k, 1.0, [0.04, 1.0, 0.04, 1e-4, 0.0])
    bs = black_price(1.0, np.exp(k), 0.2, 1.0, True)
    assert np.allclose(c, bs, atol=1e-6)


def test_fft_matches_quadrature():
    p = [0.02, 3.0, 0.04, 1.0, -0.6]
    k = np.linspace(-0.3, 0.2, 11)
    for T in [0.05, 0.5, 1.5]:
        assert np.max(np.abs(heston_call_fft(k, T, p) - heston_call_quadrature(k, T, p))) < 1e-6


def test_sabr_fit_recovers_parameters():
    T = 0.5; K = np.exp(np.linspace(-0.25, 0.15, 40))
    iv = sabr_iv(1.0, K, T, 0.18, 1.0, -0.4, 1.2)
    x = fit_sabr_slice(np.log(K), iv, T)
    assert np.allclose(x, [0.18, -0.4, 1.2], atol=1e-4)


DATA = os.path.join(os.path.dirname(__file__), "..", "data")
HAS_DATA = os.path.exists(os.path.join(DATA, "spx_chain_2026-11-04_full.csv"))


@pytest.mark.skipif(not HAS_DATA, reason="licensed option-chain data is not distributed with the repo (see data/README.md)")
def test_real_data_pipeline_smoke():
    """Runs the forward + quote pipeline on the stored 2026-11-04 chain."""
    from voltools.forward import implied_forwards, daily_rates
    from voltools.quotes import prepare_quotes
    data = DATA
    atm = pd.read_csv(os.path.join(data, "spx_atm_both_sides.csv"))
    atm = atm[atm.date >= "2026-10-01"]
    fwd = implied_forwards(atm, daily_rates(atm))
    full = pd.read_csv(os.path.join(data, "spx_chain_2026-11-04_full.csv"))
    q = prepare_quotes(full, fwd)
    assert len(q) > 1000 and q["T"].nunique() >= 10
    assert q.iv.between(0.05, 1.0).all()
    assert abs((q.iv - q.iv_vendor).mean()) < 0.01     # agrees with vendor IV within 1 vol point on average
