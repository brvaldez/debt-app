import numpy as np
import pandas as pd
import pytest

from debtapp.regression import fit_delinquency_model, standardized_coefs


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
