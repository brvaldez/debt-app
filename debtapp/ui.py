"""Streamlit building blocks shared by every page."""

import json

import pandas as pd
import streamlit as st

from debtapp import llm
from debtapp.cleaning import flag_outliers, missing_report
from debtapp.analysis import describe_series

DISCLAIMER = "Educational project using public data. Not financial advice."


def page_header(title: str, question: str, lede: str) -> None:
    """Title, the question this page answers, and a one-line takeaway."""
    st.caption(question)
    st.title(title)
    st.markdown(f"<p style='font-size:1.1rem;color:#475569;max-width:52rem'>{lede}</p>",
                unsafe_allow_html=True)


def kpi(col, label: str, value: str, context: str | None = None,
        spark: pd.Series | None = None, help: str | None = None) -> None:
    """Bordered metric with a neutral context line (no up/down arrow) and
    an optional sparkline of recent history."""
    col.metric(
        label, value, context, delta_color="off", delta_arrow="off", border=True, help=help,
        chart_data=None if spark is None else spark.dropna().tolist(), chart_type="area",
    )


def data_status(status: str) -> None:
    """Show whether FRED data is live or from the saved copy."""
    if status == "live":
        st.caption(":material/cloud_done: FRED data loaded live from the API.")
    else:
        st.caption(f":material/cloud_off: FRED unreachable, using saved data ({status}).")


def show_ai_text(result: llm.LLMResult) -> None:
    st.markdown(result.text)
    note = {"live": "Generated just now by Groq (openai/gpt-oss-120b).",
            "cache": "Saved summary from an earlier run.",
            "unavailable": "Groq could not be reached."}[result.source]
    st.caption(note)


def _cached_text(cache_key: str) -> str | None:
    path = llm.LLM_CACHE_DIR / f"{cache_key}.json"
    if path.exists():
        return json.loads(path.read_text())["text"]
    return None


def ai_box(prompt: str, cache_key: str, button_label: str = "Summarize this page") -> None:
    """AI summary panel: shows the saved summary, button asks Groq for a fresh one."""
    with st.container(border=True):
        st.markdown("#### :material/auto_awesome: AI summary")
        state_key = f"ai_{cache_key}"
        if st.button(button_label, key=f"btn_{cache_key}", icon=":material/refresh:"):
            with st.spinner("Asking Groq..."):
                st.session_state[state_key] = llm.generate(prompt, cache_key=cache_key)
        if state_key in st.session_state:
            show_ai_text(st.session_state[state_key])
        elif saved := _cached_text(cache_key):
            show_ai_text(llm.LLMResult(saved, "cache"))
        else:
            st.caption("Click the button for a plain-English summary of the numbers on this page.")


def data_quality(df: pd.DataFrame, labels: dict[str, str] | None = None) -> None:
    """Expander with descriptive stats, coverage/gaps and outlier quarters."""
    named = df.rename(columns=labels or {})
    with st.expander(":material/fact_check: Data quality: stats, gaps and outliers"):
        st.markdown("**Descriptive statistics**")
        st.dataframe(describe_series(named).round(2), width="stretch")
        st.markdown("**Coverage and missing values** (counted between each series' first and last value)")
        rep = missing_report(named)
        rep["first_date"] = pd.to_datetime(rep["first_date"]).dt.strftime("%Y-%m")
        rep["last_date"] = pd.to_datetime(rep["last_date"]).dt.strftime("%Y-%m")
        st.dataframe(rep.round(1), width="stretch")
        st.markdown("**Outlier quarters** (quarter-over-quarter change more than 3 standard deviations from normal)")
        rows = [
            {"series": c, "quarter": f"{d.year}Q{(d.month - 1) // 3 + 1}", "value": round(named.loc[d, c], 2)}
            for c in named.columns
            for d in named.index[flag_outliers(named[c])]
        ]
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        else:
            st.caption("No outlier quarters flagged.")


def quarter_label(ts: pd.Timestamp) -> str:
    return f"{ts.year}Q{(ts.month - 1) // 3 + 1}"
