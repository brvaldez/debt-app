import numpy as np
import pandas as pd

from debtapp.cleaning import common_window, flag_outliers, missing_report, to_quarterly


def test_to_quarterly_monthly_mean():
    idx = pd.to_datetime(["2020-01-01", "2020-02-01", "2020-03-01"])
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0]}, index=idx)
    q = to_quarterly(df)
    assert q.loc[pd.Timestamp("2020-01-01"), "x"] == 2.0
    assert len(q) == 1


def test_to_quarterly_keeps_quarterly_and_mid_quarter_dates():
    idx = pd.to_datetime(["2020-01-01", "2020-04-01", "2020-08-01"])
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0]}, index=idx)
    q = to_quarterly(df)
    assert q["x"].tolist() == [1.0, 2.0, 3.0]
    assert q.index[-1] == pd.Timestamp("2020-07-01")


def test_to_quarterly_drops_a_partial_last_quarter_for_monthly_series():
    months = pd.date_range("2026-01-01", "2026-10-01", freq="MS")  # October is 2026Q4 alone
    quarters = pd.to_datetime(["2026-01-01", "2026-04-01"])
    df = pd.concat([pd.Series(range(1, 11), index=months, name="monthly", dtype=float),
                    pd.Series([5.0, 6.0], index=quarters, name="quarterly")], axis=1)
    q = to_quarterly(df)
    assert q.index[-1] == pd.Timestamp("2026-07-01")  # the October-only quarter is gone
    assert q["monthly"].tolist() == [2.0, 5.0, 8.0]
    assert q["quarterly"].tolist()[:2] == [5.0, 6.0]


def test_missing_report_counts_inner_gaps():
    idx = pd.date_range("2020-01-01", periods=5, freq="QS")
    df = pd.DataFrame({"x": [np.nan, 1.0, np.nan, 3.0, 4.0]}, index=idx)
    rep = missing_report(df).loc["x"]
    assert rep["n_missing"] == 1
    assert rep["n_obs"] == 3
    assert rep["first_date"] == pd.Timestamp("2020-04-01")


def test_flag_outliers_spike():
    idx = pd.date_range("2000-01-01", periods=41, freq="QS")
    values = np.linspace(10, 12, 41)
    values[20:] += 50
    s = pd.Series(values, index=idx)
    flags = flag_outliers(s)
    assert flags.sum() == 1
    assert flags.iloc[20]


def test_common_window_drops_partial_rows():
    idx = pd.date_range("2020-01-01", periods=3, freq="QS")
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [np.nan, 2.0, 3.0], "c": [np.nan] * 3}, index=idx)
    out = common_window(df, ["a", "b"])
    assert len(out) == 2
    assert list(out.columns) == ["a", "b", "c"]
