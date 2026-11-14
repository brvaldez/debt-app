"""Cached loaders the Streamlit pages call. One place decides where data lives.

Pages only read saved files. Downloading is scripts/fetch_data.py's job.
"""

import json
from datetime import date

import pandas as pd
import streamlit as st

from debtapp.cleaning import to_quarterly
from debtapp.config import FETCH_INFO, FRED_SERIES, PROCESSED_DIR, RAW_DIR
from debtapp.fred import load_fred
from debtapp.nyfed import load_national_table, load_state_panel, load_state_us_total
from debtapp.scf import load_scf

NYFED_NATIONAL = RAW_DIR / "nyfed" / "hhd_c_report_2026q2.xlsx"
NYFED_STATE = RAW_DIR / "nyfed" / "area_report_by_year.xlsx"
SCF_TRIM = PROCESSED_DIR / "scf2025_trim.csv"
ONE_DAY = 86_400


@st.cache_data(ttl=ONE_DAY)
def get_fred() -> pd.DataFrame:
    """All FRED series, quarterly, from the CSVs saved by scripts/fetch_data.py.

    No API key is passed, so load_fred never touches the network here.
    """
    df, _ = load_fred(list(FRED_SERIES), None, RAW_DIR / "fred")
    return to_quarterly(df)


@st.cache_data(ttl=ONE_DAY)
def get_national_debt() -> pd.DataFrame:
    """Debt balance by type, trillions $, quarterly (NY Fed Page 3)."""
    return load_national_table(NYFED_NATIONAL, "Page 3 Data")


@st.cache_data(ttl=ONE_DAY)
def get_national_delinq() -> pd.DataFrame:
    """% of balance 90+ days delinquent by type, quarterly (NY Fed Page 12)."""
    return load_national_table(NYFED_NATIONAL, "Page 12 Data")


@st.cache_data(ttl=ONE_DAY)
def get_state_panel() -> pd.DataFrame:
    """Per-capita debt and delinquency by (state, year)."""
    return load_state_panel(NYFED_STATE)


@st.cache_data(ttl=ONE_DAY)
def get_state_us_total() -> pd.DataFrame:
    """US totals from the state file, by year."""
    return load_state_us_total(NYFED_STATE)


@st.cache_data(ttl=ONE_DAY)
def get_scf() -> pd.DataFrame:
    """Trimmed SCF 2025 extract, all implicates."""
    return load_scf(SCF_TRIM)


def data_as_of() -> str:
    """Latest period of each source, then the download date, for the page footers.

    The sources end at different times, so each gets its own date:
    'Data through 2026Q2 (NY Fed national) · states Q4 2025 · SCF 2025 · downloaded 2026-11-13'.
    """
    last = get_national_debt().index[-1]
    quarter = f"{last.year}Q{(last.month - 1) // 3 + 1}"
    state_year = int(get_state_panel().index.get_level_values("year").max())
    try:
        downloaded = json.loads(FETCH_INFO.read_text())["downloaded"]
    except (OSError, ValueError, KeyError):
        newest = max(p.stat().st_mtime for p in (RAW_DIR / "fred").glob("*.csv"))
        downloaded = date.fromtimestamp(newest).isoformat()
    return (f"Data through {quarter} (NY Fed national) · states Q4 {state_year} · SCF 2025 · "
            f"downloaded {downloaded}")
