import numpy as np
import pandas as pd
import pytest

from debtapp.regression import (fit_changes_model, fit_delinquency_model, residual_autocorrelation,
                                standardized_coefs)


@pytest.fixture
def synthetic():
    rng = np.random.default_rng(0)
    idx = pd.date_range("1995-01-01", periods=120, freq="QS")
    x1 = rng.normal(10, 2, 120)
    x2 = rng.normal(5, 1, 120)
    y = 2 + 0.5 * x1 - 1.0 * x2 + rng.normal(0, 0.05, 120)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2}, index=idx)


def test_recovers_coefficients(synthetic):
    res = fit_delinquency_model(synthetic, "y", ["x1", "x2"])
    assert res.coef["x1"] == pytest.approx(0.5, abs=0.05)
    assert res.coef["x2"] == pytest.approx(-1.0, abs=0.05)
    assert res.r2 > 0.9
    assert res.n == 120
    assert list(res.conf_int.columns) == ["lower", "upper"]


def test_lag_reduces_n(synthetic):
    res = fit_delinquency_model(synthetic, "y", ["x1", "x2"], lag=1)
    assert res.n == 119
    assert res.start == pd.Timestamp("1995-04-01")


def test_drops_nan_rows(synthetic):
    df = synthetic.copy()
    df.iloc[10:15, 1] = np.nan
    res = fit_delinquency_model(df, "y", ["x1", "x2"])
    assert res.n == 115
    assert len(res.fitted) == len(res.actual) == 115


def test_standardized_coefs_rank(synthetic):
    res = fit_delinquency_model(synthetic, "y", ["x1", "x2"])
    std = standardized_coefs(res, synthetic, ["x1", "x2"])
    # x1 has sd 2 and coef 0.5 (effect 1.0); x2 sd 1 and coef -1.0 (effect 1.0).
    assert set(std.index) == {"x1", "x2"}
    assert std["x2"] < 0 < std["x1"]


def test_standardized_coefs_use_the_lagged_values(synthetic):
    df = synthetic.copy()
    df.iloc[-1, df.columns.get_loc("x1")] = 500  # last value is never used at lag 1
    res = fit_delinquency_model(df, "y", ["x1", "x2"], lag=1)
    lagged = standardized_coefs(res, df, ["x1", "x2"], lag=1)
    expected = res.coef["x1"] * df["x1"].shift(1).loc[res.actual.index].std() / res.actual.std()
    assert lagged["x1"] == pytest.approx(expected)
    assert abs(standardized_coefs(res, df, ["x1", "x2"])["x1"]) > abs(lagged["x1"])


def test_residual_autocorrelation_flags_trending_errors(synthetic):
    clean = fit_delinquency_model(synthetic, "y", ["x1", "x2"])
    assert 1.5 < residual_autocorrelation(clean) < 2.5
    drifting = synthetic.assign(y=synthetic["y"] + np.linspace(0, 20, 120) ** 2 / 20)
    assert residual_autocorrelation(fit_delinquency_model(drifting, "y", ["x1", "x2"])) < 1


def test_changes_model_removes_a_shared_trend():
    rng = np.random.default_rng(1)
    idx = pd.date_range("1995-01-01", periods=120, freq="QS")
    trend = np.linspace(0, 10, 120)
    df = pd.DataFrame({"y": trend + rng.normal(0, 0.3, 120), "x": trend + rng.normal(0, 0.3, 120)}, index=idx)
    assert fit_delinquency_model(df, "y", ["x"]).r2 > 0.9
    changes = fit_changes_model(df, "y", ["x"])
    assert changes.r2 < 0.2 and changes.n == 119
