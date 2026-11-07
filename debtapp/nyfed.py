"""Parsers for the NY Fed Household Debt and Credit Excel files."""

import re
from pathlib import Path

import pandas as pd

# Sheets in area_report_by_year.xlsx. Balances are $ per capita,
# *_delinq sheets are % of balance 90+ days delinquent.
STATE_SHEETS = [
    "population", "auto", "creditcard", "mortgage", "studentloan", "total",
    "auto_delinq", "creditcard_delinq", "mortgage_delinq", "studentloan_delinq",
]
US_ROW = "allUS"
_QUARTER_RE = re.compile(r"^\d\d:Q[1-4]$")


def parse_quarter_label(label: str) -> pd.Timestamp:
    """'03:Q1' -> 2003-01-01 (quarter start)."""
    yy, q = label.split(":Q")
    return pd.Timestamp(year=2000 + int(yy), month=3 * int(q) - 2, day=1)


def _snake(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def load_national_table(path: Path, sheet: str) -> pd.DataFrame:
    """Read a 'Page N Data' sheet into a quarterly float table."""
    raw = pd.read_excel(path, sheet_name=sheet, header=None)
    header_row = next(i for i, v in raw[1].items() if isinstance(v, str))
    header = raw.iloc[header_row]
    body = raw.iloc[header_row + 1 :]
    body = body[body[0].astype(str).str.match(_QUARTER_RE)]

    cols = [c for c in raw.columns[1:] if isinstance(header[c], str)]
    df = body[cols].astype(float)
    df.columns = [_snake(header[c]) for c in cols]
    df.index = pd.DatetimeIndex([parse_quarter_label(v) for v in body[0]])
    return df


def _read_state_sheet(path: Path, sheet: str) -> pd.DataFrame:
    """Long table (state, year, value) for one sheet, allUS included."""
    raw = pd.read_excel(path, sheet_name=sheet, header=None)
    header_row = raw.index[raw[0] == "state"][0]
    header = raw.iloc[header_row]
    body = raw.iloc[header_row + 1 :].dropna(subset=[0])
    year_cols = [c for c in raw.columns if str(header[c]).startswith("Q4_")]

    wide = body[[0] + year_cols].copy()
    wide.columns = ["state"] + [int(str(header[c])[3:]) for c in year_cols]
    long = wide.melt(id_vars="state", var_name="year", value_name=sheet)
    long["year"] = long["year"].astype(int)
    long[sheet] = pd.to_numeric(long[sheet], errors="coerce")
    return long.set_index(["state", "year"])


def _load_all(path: Path) -> pd.DataFrame:
    return pd.concat([_read_state_sheet(path, s) for s in STATE_SHEETS], axis=1)


def load_state_panel(path: Path) -> pd.DataFrame:
    """All state sheets side by side, index (state, year), allUS dropped."""
    panel = _load_all(path)
    return panel.drop(index=US_ROW, level="state").sort_index()


def load_state_us_total(path: Path) -> pd.DataFrame:
    """The allUS row of every state sheet, index year."""
    return _load_all(path).xs(US_ROW, level="state").sort_index()
