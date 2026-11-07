import json
from types import SimpleNamespace

import pandas as pd
import pytest

from debtapp import llm
from debtapp.llm import FALLBACK_TEXT, generate, parse_cluster_names


class FakeClient:
    def __init__(self, reply="Debt is up — but payments are manageable.", error=None):
        self.error = error
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.reply = reply

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        msg = SimpleNamespace(content=self.reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "LLM_CACHE_DIR", tmp_path)
    return tmp_path


def test_generate_live_writes_cache(cache_dir):
    res = generate("prompt", cache_key="q1", client=FakeClient(), model="m")
    assert res.source == "live"
    assert "—" not in res.text
    assert json.loads((cache_dir / "q1.json").read_text())["text"] == res.text


def test_generate_sends_model_settings(cache_dir):
    client = FakeClient()
    generate("prompt", cache_key=None, client=client, model="openai/gpt-oss-120b")
    call = client.calls[0]
    assert call["model"] == "openai/gpt-oss-120b"
    assert call["reasoning_effort"] == "low"
    assert call["max_completion_tokens"] == 1024
    assert call["messages"][0]["role"] == "system"


def test_generate_error_uses_cache(cache_dir):
    (cache_dir / "q1.json").write_text(json.dumps({"text": "saved summary"}))
    res = generate("prompt", cache_key="q1", client=FakeClient(error=RuntimeError("429")), model="m")
    assert res.source == "cache"
    assert res.text == "saved summary"


def test_generate_error_no_cache_fallback(cache_dir):
    res = generate("prompt", cache_key="q1", client=FakeClient(error=RuntimeError("down")), model="m")
    assert res.source == "unavailable"
    assert res.text == FALLBACK_TEXT


def test_personal_never_touches_disk(cache_dir):
    generate("my debts", cache_key=None, client=FakeClient(), model="m")
    generate("my debts", cache_key=None, client=FakeClient(error=RuntimeError("x")), model="m")
    assert list(cache_dir.iterdir()) == []


def test_no_key_no_call(cache_dir, monkeypatch):
    monkeypatch.setattr(llm, "get_secret", lambda name, default=None: default)
    res = generate("prompt", cache_key=None)
    assert res.source == "unavailable"
    assert res.text == FALLBACK_TEXT


def test_parse_cluster_names_fills_missing():
    text = "Cluster 0: Sunbelt Strain | High card delinquency.\nCluster 2: Coastal Mortgages | Big balances."
    names = parse_cluster_names(text, k=3)
    assert names == {0: "Sunbelt Strain", 1: "Cluster 1", 2: "Coastal Mortgages"}


def test_prompt_builders_include_numbers():
    assert "11.1" in llm.build_trend_prompt({"debt_service_now": 11.1})
    assert "Explain the model" in llm.build_trend_prompt({}, ask="Explain the model.")
    profiles = pd.DataFrame({"creditcard_delinq": [13.6], "n_states": [15]}, index=[0])
    assert "13.6" in llm.build_cluster_prompt(profiles)
    assert "5000" in llm.build_personal_prompt({"credit_card": 5000})


def test_prefer_cache_skips_call(cache_dir):
    (cache_dir / "q4.json").write_text(json.dumps({"text": "Cluster 0: Saved | x"}))
    client = FakeClient()
    res = generate("prompt", cache_key="q4", client=client, model="m", prefer_cache=True)
    assert res.source == "cache"
    assert client.calls == []
