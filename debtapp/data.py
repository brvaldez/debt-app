"""Cached loaders the Streamlit pages call. One place decides where data lives."""

import pandas as pd
import streamlit as st

from debtapp.cleaning import to_quarterly
from debtapp.config import FRED_SERIES, PROCESSED_DIR, RAW_DIR, get_secret
from debtapp.fred import load_fred
from debtapp.nyfed import load_national_table, load_state_panel, load_state_us_total
from debtapp.scf import load_scf

NYFED_NATIONAL = RAW_DIR / "nyfed" / "hhd_c_report_2026q2.xlsx"
NYFED_STATE = RAW_DIR / "nyfed" / "area_report_by_year.xlsx"
SCF_TRIM = PROCESSED_DIR / "scf2025_trim.csv"
ONE_DAY = 86_400


@st.cache_data(ttl=ONE_DAY, show_spinner="Loading FRED data...")
def get_fred(live: bool = True) -> tuple[pd.DataFrame, str]:
    """All FRED series, quarterly, plus a status line ('live' or 'cache as of ...').

    live=False skips the API and reads the saved CSVs (used by tests).
    """
    key = get_secret("FRED_API_KEY") if live else None
    df, status = load_fred(list(FRED_SERIES), key, RAW_DIR / "fred")
    return to_quarterly(df), status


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
