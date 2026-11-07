import pandas as pd

from debtapp.scf import SCF_COLUMNS, trim_scf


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
