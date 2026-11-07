"""Survey of Consumer Finances (SCF 2025) loading and peer comparisons."""

from pathlib import Path

import pandas as pd

# Columns used from the SCF summary extract (SCFP2025.csv).
SCF_COLUMNS = [
    "YY1", "Y1", "WGT", "AGE", "AGECL", "INCOME", "DEBT", "CCBAL",
    "EDN_INST", "VEH_INST", "NH_MORT", "DEBT2INC", "PIRTOTAL", "LATE60",
]


def trim_scf(raw_csv: Path, out_csv: Path) -> None:
    """Write a copy of the raw SCF extract with only SCF_COLUMNS."""
    df = pd.read_csv(raw_csv, usecols=SCF_COLUMNS)[SCF_COLUMNS]
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
