"""FRED API client with a CSV cache so the app works offline."""

from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

FRED_URL = "https://api.stlouisfed.org/fred/series/observations"
TIMEOUT_S = 15


class FredUnavailable(Exception):
    """Raised when a series can be neither fetched nor read from cache."""


def fetch_series(
    series_id: str, api_key: str, session: requests.Session | None = None
) -> pd.Series:
    """Download one FRED series as a float Series indexed by date."""
    http = session or requests.Session()
    resp = http.get(
        FRED_URL,
        params={"series_id": series_id, "api_key": api_key, "file_type": "json"},
        timeout=TIMEOUT_S,
    )
    resp.raise_for_status()
    obs = resp.json()["observations"]
    index = pd.to_datetime([o["date"] for o in obs])
    # FRED marks missing observations with ".".
    values = pd.to_numeric([o["value"] for o in obs], errors="coerce")
    return pd.Series(values, index=index, name=series_id, dtype=float)


def _read_cache(path: Path, series_id: str) -> pd.Series:
    df = pd.read_csv(path, parse_dates=["date"])
    return pd.Series(df["value"].to_numpy(dtype=float), index=df["date"], name=series_id)


def load_fred(
    ids: list[str],
    api_key: str | None,
    cache_dir: Path,
    session: requests.Session | None = None,
) -> tuple[pd.DataFrame, str]:
    """Load several series: from the API when a key is given, else from cache_dir.

    The app passes no key, so it only ever reads the saved CSVs;
    scripts/fetch_data.py passes one to download and save them.

    Returns a wide DataFrame (one column per id) and a status string:
    "live" when every series came from the API, otherwise
    "cache as of YYYY-MM-DD" (newest cache file used).
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    series: list[pd.Series] = []
    cache_times: list[float] = []

    for sid in ids:
        path = cache_dir / f"{sid}.csv"
        s = None
        if api_key:
            try:
                s = fetch_series(sid, api_key, session=session)
                s.rename_axis("date").rename("value").to_csv(path)
            except (requests.RequestException, KeyError, ValueError):
                s = None
        if s is None:
            if not path.exists():
                raise FredUnavailable(f"{sid}: no API response and no cache at {path}")
            s = _read_cache(path, sid)
            cache_times.append(path.stat().st_mtime)
        series.append(s.rename(sid))

    df = pd.concat(series, axis=1, sort=True)
    if cache_times:
        as_of = datetime.fromtimestamp(max(cache_times)).strftime("%Y-%m-%d")
        return df, f"cache as of {as_of}"
    return df, "live"
