"""Survey of Consumer Finances (SCF 2025) loading and peer comparisons."""

from pathlib import Path

import numpy as np
import pandas as pd

# Columns used from the SCF summary extract (SCFP2025.csv).
SCF_COLUMNS = [
    "YY1", "Y1", "WGT", "AGE", "AGECL", "INCOME", "DEBT", "CCBAL",
    "EDN_INST", "VEH_INST", "NH_MORT", "DEBT2INC", "PIRTOTAL", "LATE60",
]


def trim_scf(raw_csv: Path, out_csv: Path) -> None:
    """Write a copy of the raw SCF extract with only SCF_COLUMNS."""
    df = pd.read_csv(raw_csv, usecols=SCF_COLUMNS)[SCF_COLUMNS]
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)


def load_scf(path: Path) -> pd.DataFrame:
    """Read the trimmed SCF file. All 5 implicates are kept; WGT already
    sums to the household population across them, so use it as is."""
    return pd.read_csv(path)


def age_to_agecl(age: int) -> int:
    """Map an age to the SCF AGECL code (1 = under 35 ... 6 = 75+)."""
    for code, upper in enumerate((35, 45, 55, 65, 75), start=1):
        if age < upper:
            return code
    return 6


def weighted_percentile_of(values: np.ndarray, weights: np.ndarray, x: float) -> float:
    """Percent of total weight whose value is strictly below x (0 to 100).

    Strict, so the result reads as "this share of peers has less than you":
    someone with no card balance is ahead of 0% of peers, not of everyone
    else who also owes nothing. NaN values are ignored.
    """
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    ok = ~np.isnan(values)
    total = weights[ok].sum()
    if total == 0:
        return float("nan")
    return float(100 * weights[ok][values[ok] < x].sum() / total)


def peer_percentiles(
    scf: pd.DataFrame, age: int, income: float, ccbal: float, total_debt: float
) -> dict[str, float | None]:
    """Where a user ranks among SCF households in the same age group."""
    peers = scf[scf["AGECL"] == age_to_agecl(age)]
    w = peers["WGT"].to_numpy()
    dti = None
    if income > 0:
        dti = weighted_percentile_of(peers["DEBT2INC"].to_numpy(), w, total_debt / income)
    return {
        "debt_to_income": dti,
        "credit_card": weighted_percentile_of(peers["CCBAL"].to_numpy(), w, ccbal),
        "total_debt": weighted_percentile_of(peers["DEBT"].to_numpy(), w, total_debt),
    }


def weighted_share(scf: pd.DataFrame, col: str, mask: pd.Series | None = None) -> float:
    """Weighted mean of a 0/1 column, optionally within a subgroup."""
    df = scf if mask is None else scf[mask]
    return float(np.average(df[col] == 1, weights=df["WGT"]))
