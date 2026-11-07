import pandas as pd
import pytest

from debtapp.nyfed import STATE_SHEETS


@pytest.fixture
def nyfed_state_xlsx(tmp_path):
    """Mimics area_report_by_year.xlsx: junk rows, a 'state' header, allUS row."""
    path = tmp_path / "area.xlsx"
    junk = [[None, None, None]] * 8
    with pd.ExcelWriter(path) as xw:
        for i, sheet in enumerate(STATE_SHEETS):
            rows = junk + [
                ["state", "Q4_2003", "Q4_2004"],
                ["AK", 100 + i, 110 + i],
                ["FL", 200 + i, 210 + i],
                ["allUS", 150 + i, 160 + i],
            ]
            pd.DataFrame(rows).to_excel(xw, sheet_name=sheet, header=False, index=False)
    return path


@pytest.fixture
def nyfed_national_xlsx(tmp_path):
    """Mimics a 'Page N Data' sheet: title rows, header, data, footnote."""
    path = tmp_path / "hhd.xlsx"
    rows = [
        ["Total Debt Balance and Its Composition", None, None, None],
        ["Trillions of $", None, None, None],
        ["Return to Table of Contents", None, None, None],
        [None, "Mortgage", "Credit Card", "Total"],
        ["03:Q1", 4.9, 0.69, 7.2],
        ["03:Q2", 5.1, 0.70, 7.4],
        [None, None, None, None],
        ["* footnote about revisions", None, None, None],
    ]
    pd.DataFrame(rows).to_excel(path, sheet_name="Page 3 Data", header=False, index=False)
    return path
