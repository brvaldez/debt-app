"""Checks on the committed data snapshots (no network)."""

import pandas as pd

from debtapp import data
from debtapp.config import FRED_SERIES, PROCESSED_DIR, RAW_DIR
from debtapp.nyfed import load_national_table, load_state_panel


def test_fred_snapshots_exist():
    for sid in FRED_SERIES:
        path = RAW_DIR / "fred" / f"{sid}.csv"
        assert path.exists(), sid
        df = pd.read_csv(path)
        assert list(df.columns) == ["date", "value"]
        assert len(df) > 80, sid


def test_scf_trim_real_file():
    df = pd.read_csv(PROCESSED_DIR / "scf2025_trim.csv")
    assert len(df) == 21_800
    assert 1.3e8 < df["WGT"].sum() < 1.4e8


def test_state_panel_real_file():
    panel = load_state_panel(RAW_DIR / "nyfed" / "area_report_by_year.xlsx")
    states = set(panel.index.get_level_values("state"))
    assert len(states) == 52  # 50 states + DC + PR
    assert "allUS" not in states
    assert panel.index.get_level_values("year").max() >= 2025
    complete_2025 = panel.xs(2025, level="year").dropna()
    assert len(complete_2025) == 51  # PR is blank after 2016


def test_national_delinq_real_file():
    df = load_national_table(RAW_DIR / "nyfed" / "hhd_c_report_2026q2.xlsx", "Page 12 Data")
    assert "cc" in df.columns
    assert df.index[-1] == pd.Timestamp("2026-04-01")
    assert df["cc"].iloc[-1] == 12.92


def test_loaders_return_data():
    fred = data.get_fred()
    assert fred.index.freqstr.startswith("QS")
    assert set(FRED_SERIES) <= set(fred.columns)
    assert "total" in data.get_national_debt().columns
    assert "cc" in data.get_national_delinq().columns
    assert len(data.get_state_panel()) > 1000
    assert len(data.get_scf()) == 21_800


def test_get_fred_never_calls_the_api(monkeypatch):
    import debtapp.fred as fred_mod

    def boom(*a, **k):
        raise AssertionError("FRED API called")

    monkeypatch.setattr(fred_mod, "fetch_series", boom)
    monkeypatch.setenv("FRED_API_KEY", "would-be-used")
    data.get_fred.clear()
    assert len(data.get_fred()) > 80


def test_data_as_of_names_quarter_and_download_date():
    text = data.data_as_of()
    assert text.startswith("Data through 2026Q2")
    assert "downloaded" in text
