"""Download every raw data file the app uses into data/.

Run from anywhere:  python scripts/fetch_data.py
Needs FRED_API_KEY in .streamlit/secrets.toml or the environment.
"""

import json
import os
import sys
import zipfile
from datetime import date
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # so Streamlit finds .streamlit/secrets.toml

from debtapp.config import FETCH_INFO, FRED_SERIES, PROCESSED_DIR, RAW_DIR, get_secret  # noqa: E402
from debtapp.fred import load_fred  # noqa: E402
from debtapp.scf import trim_scf  # noqa: E402

# The Fed sites reject requests without a browser-like User-Agent.
HEADERS = {"User-Agent": "Mozilla/5.0 (household-debt-app class project)"}

NYFED_BASE = "https://www.newyorkfed.org/medialibrary/interactives/householdcredit/data/xls/"
NYFED_FILES = ["hhd_c_report_2026q2.xlsx", "area_report_by_year.xlsx"]
SCF_ZIP_URL = "https://www.federalreserve.gov/econres/files/scfp2025excel.zip"
SCF_MEMBER = "SCFP2025.csv"


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(url, headers=HEADERS, timeout=120)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    print(f"  saved {dest.relative_to(ROOT)} ({len(resp.content) / 1e6:.1f} MB)")


def fetch_fred() -> None:
    print("FRED API")
    key = get_secret("FRED_API_KEY")
    if not key:
        sys.exit("FRED_API_KEY not found. Add it to .streamlit/secrets.toml.")
    df, status = load_fred(list(FRED_SERIES), key, RAW_DIR / "fred")
    if status != "live":
        sys.exit(f"FRED did not answer for every series ({status}). Check the key.")
    for sid in FRED_SERIES:
        s = df[sid].dropna()
        print(f"  {sid:14s} {len(s):5d} obs  {s.index.min():%Y-%m} to {s.index.max():%Y-%m}")


def fetch_nyfed() -> None:
    print("NY Fed Household Debt and Credit files")
    for name in NYFED_FILES:
        download(NYFED_BASE + name, RAW_DIR / "nyfed" / name)


def fetch_scf() -> None:
    print("Survey of Consumer Finances 2025")
    zip_path = RAW_DIR / "scf" / "scfp2025excel.zip"
    download(SCF_ZIP_URL, zip_path)
    # Extract only the one known file, never the whole archive.
    with zipfile.ZipFile(zip_path) as zf:
        raw_csv = RAW_DIR / "scf" / SCF_MEMBER
        raw_csv.write_bytes(zf.read(SCF_MEMBER))
    out = PROCESSED_DIR / "scf2025_trim.csv"
    trim_scf(raw_csv, out)
    print(f"  saved {out.relative_to(ROOT)}")


def write_fetch_info() -> None:
    """Record the download date; the app shows it in every page footer."""
    FETCH_INFO.write_text(json.dumps({"downloaded": date.today().isoformat()}) + "\n")


if __name__ == "__main__":
    fetch_fred()
    fetch_nyfed()
    fetch_scf()
    write_fetch_info()
    print("Done.")
