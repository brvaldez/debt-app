"""Quarterly alignment, missing-data report and outlier flags."""

import pandas as pd


def to_quarterly(df: pd.DataFrame) -> pd.DataFrame:
    """Average every column into quarter-start dates (2020-01-01 = 2020Q1).

    A monthly series whose newest quarter is still missing a month (October
    only, say) gets no value for that quarter: one month is not a quarter.
    Series that are quarterly to begin with are left alone.
    """
    out = df.resample("QS").mean()
    counts = df.resample("QS").count()
    for col in df.columns:
        s = df[col].dropna()
        if len(s) < 3:
            continue
        monthly = s.index.to_series().diff().median() < pd.Timedelta(days=45)
        last = counts.index[counts[col] > 0][-1]
        if monthly and counts.loc[last, col] < 3:
            out.loc[last, col] = float("nan")
    filled = out.dropna(how="all")
    return out.loc[: filled.index[-1]] if len(filled) else out


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: coverage and gaps between its first and last value."""
    rows = {}
    for col in df.columns:
        s = df[col]
        first, last = s.first_valid_index(), s.last_valid_index()
        inner = s.loc[first:last] if first is not None else s.iloc[0:0]
        n_missing = int(inner.isna().sum())
        rows[col] = {
            "first_date": first,
            "last_date": last,
            "n_obs": int(inner.notna().sum()),
            "n_missing": n_missing,
            "pct_missing": 100 * n_missing / len(inner) if len(inner) else 0.0,
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def flag_outliers(s: pd.Series, z: float = 3.0) -> pd.Series:
    """True where the period-over-period change has |z-score| above z."""
    change = s.diff()
    scores = (change - change.mean()) / change.std()
    return (scores.abs() > z).fillna(False).astype(bool)


def common_window(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Rows where every column in cols has a value."""
    return df.dropna(subset=cols)
