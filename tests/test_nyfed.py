import pandas as pd

from debtapp.nyfed import (
    load_national_table,
    load_state_panel,
    load_state_us_total,
    parse_quarter_label,
)


def test_parse_quarter_label():
    assert parse_quarter_label("03:Q1") == pd.Timestamp("2003-01-01")
    assert parse_quarter_label("26:Q2") == pd.Timestamp("2026-04-01")


def test_load_national_table_drops_footnotes(nyfed_national_xlsx):
    df = load_national_table(nyfed_national_xlsx, "Page 3 Data")
    assert len(df) == 2
    assert list(df.columns) == ["mortgage", "credit_card", "total"]
    assert df.index[0] == pd.Timestamp("2003-01-01")
    assert df["total"].dtype == float


def test_load_state_panel_shape(nyfed_state_xlsx):
    panel = load_state_panel(nyfed_state_xlsx)
    assert list(panel.index.names) == ["state", "year"]
    assert set(panel.index.get_level_values("state")) == {"AK", "FL"}
    assert set(panel.index.get_level_values("year")) == {2003, 2004}
    assert "creditcard_delinq" in panel.columns
    assert panel.loc[("FL", 2004), "population"] == 210


def test_load_state_us_total_has_allus_only(nyfed_state_xlsx):
    us = load_state_us_total(nyfed_state_xlsx)
    assert list(us.index) == [2003, 2004]
    assert us.loc[2003, "population"] == 150
