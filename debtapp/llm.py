"""Groq LLM calls with a disk cache and a fallback, so pages never break."""

import json
import re
from dataclasses import dataclass
from typing import Literal

import pandas as pd

from debtapp.config import LLM_CACHE_DIR, get_secret

DEFAULT_MODEL = "openai/gpt-oss-120b"
FALLBACK_TEXT = (
    "AI summary unavailable right now. The charts and numbers above are complete without it."
)
SYSTEM_PROMPT = (
    "You are an economist explaining US household debt data to a general audience. "
    "Write in plain English, short sentences, at most 150 words. Use only the numbers "
    "you are given and do not invent any. Do not use em dashes. When the question is "
    "about one person's finances, end with: Not financial advice."
)


@dataclass
class LLMResult:
    text: str
    source: Literal["live", "cache", "unavailable", "template"]


PLAN_SYSTEM_PROMPT = (
    "You write a personal debt payoff plan for one person, in plain, kind English. "
    "Every number you need is in the facts. Copy numbers exactly as written and never "
    "calculate, round or invent one; text with any other number is thrown away. "
    "Use these markdown sections in this order: '### Your situation', '### The plan' "
    "(the method, the order and why), '### This month' (the payment to each debt), "
    "'### Three ways to pay' (a table with columns Scenario | Debt-free in | Total interest "
    "for minimums only, your plan and $100 more, then one sentence on what $100 more "
    "changes), '### Watch out for'. At most 280 words. Do not use em dashes. "
    "End with: Not financial advice."
)


def build_plan_prompt(facts: dict[str, str]) -> str:
    """Prompt for the payoff plan; facts are already computed and formatted."""
    return "Write this person's debt payoff plan from these facts.\n\n" + _format_stats(facts)


def _clean(text: str) -> str:
    """Strip em dashes (house style) and surrounding whitespace."""
    return text.replace(" — ", ", ").replace("—", ", ").strip()


def _format_stats(stats: dict) -> str:
    return "\n".join(f"- {k}: {v}" for k, v in stats.items())


def build_cluster_prompt(profiles: pd.DataFrame) -> str:
    """Prompt asking for a short name and one sentence per state cluster."""
    table = profiles.round(1).to_string()
    k = len(profiles)
    return (
        f"These are {k} clusters of US states by per-person debt ($) and % of balances "
        "90+ days delinquent. For each cluster give a 2 to 4 word name and one sentence. "
        "A good name says where (use the region if the example states share one) and how "
        "stretched people are (high or low delinquency), like 'Southern Card Strain'. "
        "Reply with exactly one line per cluster in the form "
        "'Cluster N: Name | sentence' and nothing else.\n\n" + table
    )


def build_personal_prompt(profile: dict) -> str:
    """Prompt for the 'Where do you stand?' read on one person's numbers."""
    return (
        "A person entered their finances. Explain in plain English how they compare "
        "with their peers and their state, what stands out, and what to look at first. "
        "Be kind and specific.\n\n" + _format_stats(profile)
    )


def parse_cluster_names(text: str, k: int) -> dict[int, str]:
    """Pull 'Cluster N: Name | ...' lines; missing clusters get 'Cluster N'."""
    names = {i: f"Cluster {i}" for i in range(k)}
    for m in re.finditer(r"Cluster\s+(\d+)\s*:\s*([^|\n]+)", text):
        i = int(m.group(1))
        if i in names:
            names[i] = m.group(2).strip()
    return names


def _cache_path(cache_key: str):
    return LLM_CACHE_DIR / f"{cache_key}.json"


def load_cached(cache_key: str) -> LLMResult | None:
    """Saved text for cache_key, or None. Never calls Groq."""
    path = _cache_path(cache_key)
    if path.exists():
        return LLMResult(json.loads(path.read_text())["text"], "cache")
    return None


def generate(
    prompt: str,
    *,
    cache_key: str | None,
    client=None,
    model: str | None = None,
    prefer_cache: bool = False,
    system: str = SYSTEM_PROMPT,
    max_tokens: int = 1024,
) -> LLMResult:
    """Ask Groq; on success cache under cache_key. On any failure return the
    cached text if there is one, else FALLBACK_TEXT.

    prefer_cache=True returns saved text without calling Groq when it exists.
    cache_key=None (personal data) never reads or writes disk.
    """
    if prefer_cache and cache_key and _cache_path(cache_key).exists():
        return LLMResult(json.loads(_cache_path(cache_key).read_text())["text"], "cache")
    try:
        if client is None:
            key = get_secret("GROQ_API_KEY")
            if not key:
                raise RuntimeError("GROQ_API_KEY not set")
            import groq

            client = groq.Groq(api_key=key)
        resp = client.chat.completions.create(
            model=model or get_secret("GROQ_MODEL", DEFAULT_MODEL),
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_completion_tokens=max_tokens,
            reasoning_effort="low",
        )
        text = _clean(resp.choices[0].message.content or "")
        if not text:
            raise RuntimeError("empty reply")
    except Exception:
        if cache_key and _cache_path(cache_key).exists():
            saved = json.loads(_cache_path(cache_key).read_text())
            return LLMResult(saved["text"], "cache")
        return LLMResult(FALLBACK_TEXT, "unavailable")

    if cache_key:
        LLM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _cache_path(cache_key).write_text(json.dumps({"text": text}, indent=2))
    return LLMResult(text, "live")
