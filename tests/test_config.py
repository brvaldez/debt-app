from debtapp.config import FRED_SERIES, get_secret


def test_get_secret_reads_env(monkeypatch):
    monkeypatch.setenv("FRED_API_KEY", "abc")
    assert get_secret("FRED_API_KEY") == "abc"


def test_get_secret_default_when_missing(monkeypatch):
    monkeypatch.delenv("NOPE", raising=False)
    assert get_secret("NOPE", "x") == "x"


def test_fred_series_ids():
    assert set(FRED_SERIES) == {
        "REVOLSL", "TOTALSL", "TDSP", "CDSP", "DRCCLACBS",
        "DRCLACBS", "DRSFRMACBS", "TERMCBCCALLNS", "UNRATE", "FEDFUNDS",
        "CPIAUCSL", "DSPI", "POPTHM",
    }
