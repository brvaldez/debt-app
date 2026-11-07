import math

import pandas as pd
import pytest
import requests

from debtapp.fred import FredUnavailable, fetch_series, load_fred


class FakeResponse:
    def __init__(self, observations):
        self._observations = observations

    def raise_for_status(self):
        pass

    def json(self):
        return {"observations": self._observations}


class FakeSession:
    def __init__(self, observations=None, error=None):
        self.observations = observations or []
        self.error = error
        self.calls = 0

    def get(self, url, params=None, timeout=None):
        self.calls += 1
        if self.error:
            raise self.error
        return FakeResponse(self.observations)


OBS = [
    {"date": "2020-01-01", "value": "1.5"},
    {"date": "2020-04-01", "value": "."},
]


def write_cache(cache_dir, series_id):
    pd.DataFrame({"date": ["2019-01-01", "2019-04-01"], "value": [9.0, 8.0]}).to_csv(
        cache_dir / f"{series_id}.csv", index=False
    )


def test_fetch_series_parses_dot_as_nan():
    s = fetch_series("TDSP", "key", session=FakeSession(OBS))
    assert s.name == "TDSP"
    assert s.iloc[0] == 1.5
    assert math.isnan(s.iloc[1])
    assert pd.api.types.is_datetime64_any_dtype(s.index)


def test_load_fred_writes_cache(tmp_path):
    df, status = load_fred(["TDSP"], "key", tmp_path, session=FakeSession(OBS))
    assert (tmp_path / "TDSP.csv").exists()
    assert status == "live"
    assert df["TDSP"].iloc[0] == 1.5


def test_load_fred_falls_back_to_cache(tmp_path):
    write_cache(tmp_path, "TDSP")
    session = FakeSession(error=requests.ConnectionError("down"))
    df, status = load_fred(["TDSP"], "key", tmp_path, session=session)
    assert df["TDSP"].tolist() == [9.0, 8.0]
    assert status.startswith("cache as of")


def test_load_fred_no_key_uses_cache(tmp_path):
    write_cache(tmp_path, "TDSP")
    session = FakeSession(OBS)
    df, status = load_fred(["TDSP"], None, tmp_path, session=session)
    assert session.calls == 0
    assert df["TDSP"].tolist() == [9.0, 8.0]
    assert status.startswith("cache as of")


def test_load_fred_raises_when_nothing(tmp_path):
    session = FakeSession(error=requests.ConnectionError("down"))
    with pytest.raises(FredUnavailable):
        load_fred(["TDSP"], "key", tmp_path, session=session)
