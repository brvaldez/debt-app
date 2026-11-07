import pandas as pd
import pytest

from debtapp.analysis import correlation_matrix, describe_series, growth_table, index_to, peak_and_now


@pytest.fixture
def two_years():
    idx = pd.date_range("2020-01-01", periods=9, freq="QS")
    return pd.DataFrame({"x": [100, 102, 105, 108, 110, 113, 116, 118, 121.0]}, index=idx)


def test_growth_table_cagr(two_years):
    g = growth_table(two_years, ["x"], "2020-01-01", "2022-01-01").loc["x"]
    assert g["start_value"] == 100
    assert g["end_value"] == 121
    assert g["pct_change"] == pytest.approx(21.0)
    assert g["cagr_pct"] == pytest.approx(10.0, abs=0.01)


def test_peak_and_now(two_years):
    s = two_years["x"].copy()
    s.iloc[4] = 200
    out = peak_and_now(s)
    assert out["peak"] == 200
    assert out["peak_date"] == pd.Timestamp("2021-01-01")
    assert out["now"] == 121
    assert out["pct_of_peak"] == pytest.approx(60.5)


def test_index_to_base(two_years):
    idx = index_to(two_years, "2021-01-01")
    assert idx.loc["2021-01-01", "x"] == 100
    assert idx.loc["2022-01-01", "x"] == pytest.approx(110.0)


def test_describe_and_correlation(two_years):
    df = two_years.assign(y=two_years["x"] * 2)
    assert list(describe_series(df).columns) == ["count", "mean", "std", "min", "median", "max"]
    assert correlation_matrix(df, ["x", "y"]).loc["x", "y"] == pytest.approx(1.0)
