"""Checks on the committed data snapshots (no network)."""

import pandas as pd

from debtapp.config import FRED_SERIES, PROCESSED_DIR, RAW_DIR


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
