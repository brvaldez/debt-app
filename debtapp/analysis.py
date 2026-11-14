"""Descriptive statistics shared by the pages."""

import pandas as pd


def growth_table(df: pd.DataFrame, cols: list[str], start: str, end: str) -> pd.DataFrame:
    """Value at start and end, % change and compound annual growth rate."""
    s0, s1 = pd.Timestamp(start), pd.Timestamp(end)
    years = (s1 - s0).days / 365.25
    rows = {}
    for c in cols:
        v0 = df[c].loc[:s0].dropna().iloc[-1]
        v1 = df[c].loc[:s1].dropna().iloc[-1]
        rows[c] = {
            "start_value": v0,
            "end_value": v1,
            "pct_change": 100 * (v1 / v0 - 1),
            "cagr_pct": 100 * ((v1 / v0) ** (1 / years) - 1) if years > 0 else float("nan"),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def peak_and_now(s: pd.Series) -> dict:
    """Historical peak, latest value, and latest as % of peak."""
    s = s.dropna()
    return {
        "peak": s.max(),
        "peak_date": s.idxmax(),
        "now": s.iloc[-1],
        "now_date": s.index[-1],
        "pct_of_peak": 100 * s.iloc[-1] / s.max(),
    }


def record_status(s: pd.Series, near_pct: float = 97) -> str:
    """'at', 'near' or 'below': where the latest value sits against the series' record.

    Pages use this instead of hardcoding "record high", so the wording stays
    true when a new quarter of data comes in below the peak.
    """
    p = peak_and_now(s)
    if p["now"] >= p["peak"]:
        return "at"
    return "near" if p["pct_of_peak"] >= near_pct else "below"


def index_to(df: pd.DataFrame, base_date: str) -> pd.DataFrame:
    """Rescale each column so its value at base_date is 100."""
    base = df.loc[:pd.Timestamp(base_date)].ffill().iloc[-1]
    return 100 * df / base


def describe_series(df: pd.DataFrame) -> pd.DataFrame:
    """count, mean, std, min, median, max per column."""
    d = df.describe().T.rename(columns={"50%": "median"})
    return d[["count", "mean", "std", "min", "median", "max"]]


def correlation_matrix(df: pd.DataFrame, cols: list[str], method: str = "pearson") -> pd.DataFrame:
    return df[cols].corr(method=method)


def to_real(df: pd.DataFrame, cpi: pd.Series) -> pd.DataFrame:
    """Restate dollar columns in prices of df's latest quarter."""
    cpi = cpi.reindex(df.index).ffill()
    return df.mul(cpi.iloc[-1] / cpi, axis=0)


def debt_to_income(debt_trillions: pd.Series, income_billions: pd.Series) -> pd.Series:
    """Total debt divided by a year of disposable income (DSPI is an annual rate)."""
    return (1000 * debt_trillions / income_billions.reindex(debt_trillions.index)).rename("debt_to_income")
