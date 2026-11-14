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


def test_to_real_uses_latest_prices():
    from debtapp.analysis import to_real
    idx = pd.date_range("2020-01-01", periods=3, freq="QS")
    debt = pd.DataFrame({"total": [10.0, 11.0, 12.0]}, index=idx)
    cpi = pd.Series([100.0, 110.0, 120.0, 130.0], index=pd.date_range("2020-01-01", periods=4, freq="QS"))
    real = to_real(debt, cpi)
    # Prices are taken at the debt's last quarter (120), not CPI's last (130).
    assert real["total"].tolist() == pytest.approx([12.0, 12.0, 12.0])


def test_debt_to_income_units():
    from debtapp.analysis import debt_to_income
    idx = pd.date_range("2020-01-01", periods=2, freq="QS")
    debt_trillions = pd.Series([18.0, 20.0], index=idx)
    income_billions = pd.Series([20_000.0, 25_000.0], index=idx)
    assert debt_to_income(debt_trillions, income_billions).tolist() == pytest.approx([0.9, 0.8])


def test_real_debt_below_2008_on_saved_data():
    from debtapp import data
    from debtapp.analysis import to_real
    debt, fred = data.get_national_debt(), data.get_fred()
    real = to_real(debt[["total"]], fred["CPIAUCSL"])["total"]
    assert real.iloc[-1] < real.loc["2008-07-01"]


def test_record_status_follows_the_latest_value():
    from debtapp.analysis import record_status
    idx = pd.date_range("2020-01-01", periods=4, freq="QS")
    assert record_status(pd.Series([1, 2, 3, 4.0], index=idx)) == "at"
    assert record_status(pd.Series([1, 2, 4, 3.95], index=idx)) == "near"
    assert record_status(pd.Series([1, 4, 3, 2.0], index=idx)) == "below"
