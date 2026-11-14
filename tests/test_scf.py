import numpy as np
import pandas as pd
import pytest

from debtapp.scf import (
    SCF_COLUMNS,
    age_to_agecl,
    peer_percentiles,
    trim_scf,
    weighted_percentile_of,
    weighted_share,
)


def test_trim_scf_keeps_only_needed_columns(tmp_path):
    raw = pd.DataFrame({c: [1, 2] for c in SCF_COLUMNS})
    raw["EXTRA"] = [0, 0]
    src = tmp_path / "raw.csv"
    out = tmp_path / "processed" / "trim.csv"
    raw.to_csv(src, index=False)

    trim_scf(src, out)

    result = pd.read_csv(out)
    assert list(result.columns) == SCF_COLUMNS
    assert len(result) == 2


@pytest.fixture
def tiny_scf():
    # Three under-35 households (AGECL 1) and three 35-44 (AGECL 2).
    return pd.DataFrame({
        "WGT": [1.0, 1.0, 2.0, 1.0, 1.0, 1.0],
        "AGECL": [1, 1, 1, 2, 2, 2],
        "DEBT2INC": [0.1, 0.5, 1.0, 2.0, 3.0, 4.0],
        "CCBAL": [0.0, 1000.0, 5000.0, 0.0, 0.0, 9000.0],
        "DEBT": [1000.0, 20000.0, 50000.0, 0.0, 1.0, 2.0],
        "LATE60": [0, 1, 0, 0, 0, 1],
    })


def test_weighted_percentile_basic():
    # Strictly below: only the value 1 (weight 1 of 4) is under 2.
    assert weighted_percentile_of(np.array([1, 2, 3]), np.array([1, 1, 2]), 2) == 25.0
    assert weighted_percentile_of(np.array([1, 2, 3]), np.array([1, 1, 2]), 2.5) == 50.0


def test_weighted_percentile_ties_do_not_count_as_lower():
    # Three households owe nothing: someone who also owes nothing is ahead of nobody.
    assert weighted_percentile_of(np.array([0, 0, 0, 500]), np.array([1, 1, 1, 1]), 0) == 0.0


def test_weighted_percentile_above_max_is_100():
    assert weighted_percentile_of(np.array([1, 2, 3]), np.array([1, 1, 1]), 99) == 100.0


def test_weighted_percentile_ignores_nan():
    assert weighted_percentile_of(np.array([1, np.nan, 3]), np.array([1, 5, 1]), 2) == 50.0


def test_age_to_agecl_edges():
    assert [age_to_agecl(a) for a in (34, 35, 74, 75)] == [1, 2, 5, 6]


def test_peer_percentiles_zero_income_returns_none(tiny_scf):
    out = peer_percentiles(tiny_scf, age=30, income=0, ccbal=1000, total_debt=20000)
    assert out["debt_to_income"] is None
    assert out["credit_card"] == 25.0  # only the $0 household is strictly below $1,000
    assert out["total_debt"] == 25.0


def test_peer_percentiles_huge_ratio(tiny_scf):
    out = peer_percentiles(tiny_scf, age=30, income=1, ccbal=0, total_debt=1e9)
    assert out["debt_to_income"] == 100.0


def test_weighted_share_with_mask(tiny_scf):
    assert weighted_share(tiny_scf, "LATE60") == pytest.approx(2 / 7)
    assert weighted_share(tiny_scf, "LATE60", tiny_scf["AGECL"] == 1) == pytest.approx(0.25)
