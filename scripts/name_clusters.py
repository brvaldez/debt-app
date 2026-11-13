"""Ask Groq once for state group names, for every data year and k.

Run from anywhere:  python scripts/name_clusters.py [--force]
Needs GROQ_API_KEY in .streamlit/secrets.toml or the environment.
Saves data/llm_cache/q4_{year}_k{k}.json, which the States page reads.
Skips files that already exist unless --force. Safe to rerun after a
rate-limit stop: it picks up where it left off.
"""

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # so Streamlit finds .streamlit/secrets.toml

from debtapp import llm  # noqa: E402
from debtapp.clustering import cluster_states, state_features  # noqa: E402
from debtapp.config import LLM_CACHE_DIR, RAW_DIR  # noqa: E402
from debtapp.nyfed import load_state_panel  # noqa: E402

K_RANGE = range(2, 9)
PAUSE_S = 3  # stays under Groq's free-tier requests per minute
RETRIES = 3


def cluster_prompt(X, k: int) -> str:
    """Cluster averages plus up to six example states per cluster."""
    labels, profiles = cluster_states(X, k)
    members = labels.groupby(labels).apply(lambda s: ", ".join(sorted(s.index)[:6]))
    return llm.build_cluster_prompt(profiles.assign(example_states=members))


def name_one(prompt: str, k: int) -> str | None:
    """Groq text with a name for every cluster, or None after RETRIES tries."""
    for attempt in range(1, RETRIES + 1):
        result = llm.generate(prompt, cache_key=None)
        if result.source == "live":
            names = llm.parse_cluster_names(result.text, k)
            if all(not n.startswith("Cluster ") for n in names.values()):
                return result.text
        time.sleep(PAUSE_S * 10 * attempt)  # back off: likely a rate limit
    return None


def main() -> None:
    force = "--force" in sys.argv
    panel = load_state_panel(RAW_DIR / "nyfed" / "area_report_by_year.xlsx")
    years = sorted(panel.index.get_level_values("year").unique())
    LLM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    done = skipped = failed = 0
    for year in years:
        X = state_features(panel, year)
        for k in K_RANGE:
            path = LLM_CACHE_DIR / f"q4_{year}_k{k}.json"
            if path.exists() and not force:
                skipped += 1
                continue
            text = name_one(cluster_prompt(X, k), k)
            if text is None:
                failed += 1
                print(f"  {year} k={k}: failed, rerun later")
                continue
            path.write_text(json.dumps({"text": text}, indent=2))
            done += 1
            print(f"  {year} k={k}: " + " / ".join(llm.parse_cluster_names(text, k).values()))
            time.sleep(PAUSE_S)
    print(f"Done: {done} named, {skipped} already saved, {failed} failed.")


if __name__ == "__main__":
    main()
