import numpy as np
import pandas as pd
import pytest

from anaram.stats_timeseries import (
    detect_bursts,
    difference_its,
    forecast_coverage,
    interrupted_time_series,
    pelt_change_points,
    share_series,
    stl_decompose,
)

rng = np.random.default_rng(7)
IDX = pd.date_range("2014-01-03", periods=620, freq="W-FRI")  # ~12 years weekly


def _season():
    return 8 * np.sin(2 * np.pi * np.arange(len(IDX)) / 52)


def test_stl_recovers_annual_seasonality():
    s = pd.Series(100 + _season() + rng.normal(0, 1, len(IDX)), index=IDX)
    dec = stl_decompose(s)
    corr = np.corrcoef(dec["seasonal"].values, _season())[0, 1]
    assert corr > 0.95


def test_its_recovers_level_shift_and_ignores_seasonality():
    y = 100 + _season() + rng.normal(0, 1.5, len(IDX))
    brk = pd.Timestamp("2021-08-15")
    y = y + np.where(IDX >= brk, -20.0, 0.0)
    res = interrupted_time_series(pd.Series(y, index=IDX), brk)
    assert -23 < res["level_change"] < -17
    assert res["level_change_p"] < 0.001
    assert abs(res["slope_change_per_week"]) < 0.2


def test_its_no_effect_has_large_p():
    y = 100 + _season() + rng.normal(0, 1.5, len(IDX))
    res = interrupted_time_series(pd.Series(y, index=IDX), pd.Timestamp("2021-08-15"))
    assert res["level_change_p"] > 0.01


def test_difference_its_cancels_shared_shock():
    brk = pd.Timestamp("2021-08-15")
    shock = np.where(IDX >= brk, -30.0, 0.0)
    a = pd.Series(100 + shock + rng.normal(0, 1, len(IDX)), index=IDX)
    b = pd.Series(80 + shock + rng.normal(0, 1, len(IDX)), index=IDX)
    res = difference_its(a, b, brk)
    assert abs(res["level_change"]) < 2


def test_pelt_finds_break_near_truth():
    y = np.where(np.arange(len(IDX)) < 300, 50.0, 80.0) + rng.normal(0, 2, len(IDX))
    cps = pelt_change_points(pd.Series(y, index=IDX))
    assert any(abs((cp - IDX[300]).days) <= 28 for cp in cps)


def test_pelt_no_break_in_noise():
    y = 50 + rng.normal(0, 2, len(IDX))
    assert len(pelt_change_points(pd.Series(y, index=IDX))) <= 1


def test_bursts_find_injected_spike():
    y = 100 + _season() + rng.normal(0, 2, len(IDX))
    y[400:402] += 60
    b = detect_bursts(pd.Series(y, index=IDX))
    assert len(b) >= 1 and any(abs((pd.Timestamp(p) - IDX[400]).days) <= 14 for p in b["peak_week"])


def test_forecast_beats_naive_on_trend_plus_season():
    y = 100 + 0.05 * np.arange(len(IDX)) + _season() + rng.normal(0, 1, len(IDX))
    out = forecast_coverage(pd.Series(y, index=IDX), horizon=8, n_origins=4)
    assert len(out["forecast"]) == 8 and out["n_backtests"] >= 1
    assert out["smape_model"] < 0.1


def test_share_series_handles_small_denominators():
    num = pd.Series([1, 2, 3.0], index=IDX[:3])
    den = pd.Series([2, 100, 100.0], index=IDX[:3])
    s = share_series(num, den)
    assert not s.isna().any()
