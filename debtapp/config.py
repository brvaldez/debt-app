"""Project-wide constants, data paths and secret lookup."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
LLM_CACHE_DIR = ROOT / "data" / "llm_cache"
# Written by scripts/fetch_data.py: {"downloaded": "YYYY-MM-DD"}.
FETCH_INFO = RAW_DIR / "fetch_info.json"

# FRED series used by the app, ID -> short label for charts.
FRED_SERIES: dict[str, str] = {
    "REVOLSL": "Revolving consumer credit ($M)",
    "TOTALSL": "Total consumer credit ($M)",
    "TDSP": "Household debt service ratio (%)",
    "CDSP": "Consumer debt service ratio (%)",
    "DRCCLACBS": "Credit card delinquency rate, banks (%)",
    "DRCLACBS": "Consumer loan delinquency rate, banks (%)",
    "DRSFRMACBS": "Mortgage delinquency rate, banks (%)",
    "TERMCBCCALLNS": "Credit card interest rate (%)",
    "UNRATE": "Unemployment rate (%)",
    "FEDFUNDS": "Fed funds rate (%)",
    "CPIAUCSL": "Consumer price index (1982-84 = 100)",
    "DSPI": "Disposable personal income ($B, annual rate)",
    "POPTHM": "Population (thousands)",
}

# Periods shaded on time-series charts.
EVENTS: dict[str, tuple[str, str]] = {
    "Great Recession": ("2007-12-01", "2009-06-30"),
    "COVID": ("2020-02-01", "2020-04-30"),
}

# SCF AGECL codes -> labels.
AGECL_LABELS: dict[int, str] = {
    1: "Under 35",
    2: "35-44",
    3: "45-54",
    4: "55-64",
    5: "65-74",
    6: "75+",
}


def get_secret(name: str, default: str | None = None) -> str | None:
    """Return a secret from the environment, then Streamlit secrets, else default.

    Never raises: a missing secrets.toml or running outside Streamlit just
    falls through to the default.
    """
    value = os.environ.get(name)
    if value:
        return value
    try:
        import streamlit as st

        value = st.secrets.get(name)
    except Exception:
        value = None
    return value or default
