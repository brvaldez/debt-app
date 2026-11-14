"""Streamlit building blocks shared by every page.

The look (eyebrow labels, white panels, callouts, dark sidebar) is ported
from the Figma Make redesign. Panels are keyed containers, so the CSS below
targets their stable `st-key-panel_*` class instead of Streamlit internals.
"""

import html
import re
from contextlib import contextmanager

import pandas as pd
import streamlit as st

from debtapp.cleaning import flag_outliers, missing_report
from debtapp.analysis import describe_series

DISCLAIMER = "Educational project using public data. Not financial advice."


CSS = """
<style>
.block-container { max-width: 1260px; padding-top: 2.4rem; }
h1, h2, h3, h4 { letter-spacing: -0.02em; }

/* Sidebar: dark navy, highlighted current page */
[data-testid="stSidebarNav"] a { border-radius: .5rem; }
[data-testid="stSidebarNav"] a:hover { background: #1B2A44; }
[data-testid="stSidebarNav"] a[aria-current="page"] { background: #263A5A; box-shadow: inset 3px 0 #4D83E7; }
[data-testid="stSidebarNav"] a[aria-current="page"] span { color: #FFFFFF; font-weight: 600; }
[data-testid="stNavSectionHeader"] { color: #65748D !important; text-transform: uppercase;
  letter-spacing: .12rem; font-size: .66rem; font-weight: 700; }
.sidebar-note { margin: 1.6rem 0 .6rem; padding: .9rem 1rem; border: 1px solid #2C3B54;
  border-radius: .65rem; background: #17253E; }
.sidebar-note b { display: block; color: #EEF3FB; font-size: .8rem; margin-bottom: .3rem; }
.sidebar-note p { color: #8392A8; font-size: .72rem; line-height: 1.5; margin: 0; }
.data-fresh { color: #8392A8; font-size: .7rem; padding: .3rem .2rem; }
.data-fresh i { display: inline-block; width: 6px; height: 6px; margin-right: 7px; border-radius: 50%;
  background: #51B489; box-shadow: 0 0 0 3px rgba(81,180,137,.15); }

/* Type */
.eyebrow { color: #3A6DCA; font-size: .68rem; line-height: 1; font-weight: 800;
  letter-spacing: .12rem; text-transform: uppercase; }
.page-head { margin: .2rem 0 1.6rem; }
.page-head h1 { font: 800 2.3rem/1.15 Manrope, sans-serif; letter-spacing: -.08rem;
  color: #17233A; margin: .6rem 0 .5rem; padding: 0; }
.page-head p { max-width: 52rem; color: #667287; font-size: 1.02rem; line-height: 1.6; margin: 0; }
.panel-head { margin-bottom: .2rem; }
.panel-head h3 { font: 700 1.1rem/1.3 Manrope, sans-serif; color: #1C2940; margin: .35rem 0 .1rem; padding: 0; }
.panel-head p { margin: 0; color: #8B95A4; font-size: .8rem; }

/* Cards: metrics and panels sit on white over the gray page */
[data-testid="stMetric"] { background: #FFFFFF; box-shadow: 0 2px 5px rgba(24,38,63,.03); }
[data-testid="stMetricLabel"] p { color: #69758A; font-size: .8rem; font-weight: 600; }
[data-testid="stMetricValue"] { font-family: Manrope, sans-serif; letter-spacing: -.04rem; }
[class*="st-key-panel_"], [class*="st-key-card_"], [data-testid="stForm"] { background: #FFFFFF;
  box-shadow: 0 2px 5px rgba(24,38,63,.03); }

/* Streamlit paints Plotly charts in the page gray; inside cards they should be white */
[class*="st-key-panel_"] .svg-container > .main-svg:first-of-type { background: #FFFFFF !important; }
[class*="st-key-panel_"] .plotly .bg { fill: #FFFFFF !important; }

/* Two-plan cards on "Where do you stand?": three metrics share one card */
.st-key-panel_cheapest [data-testid="stMetricValue"],
.st-key-panel_fastest_wins [data-testid="stMetricValue"] { font-size: 1.45rem; }

/* Callouts */
.callout { margin: .4rem 0 .6rem; padding: .85rem 1rem;
  border-radius: .5rem; background: #EEF4FD; color: #4F5D72; font-size: .9rem; line-height: 1.55; }
.callout > b:first-child { color: #2864D7; margin-right: .5rem; }
.callout.warning { background: #FFF3EE; }
.callout.warning > b:first-child { color: #C9522F; }

/* Home */
.hero { display: flex; justify-content: space-between; gap: 2rem; align-items: flex-end; margin: .1rem 0 1.8rem; }
.hero h1 { font: 800 3rem/1.06 Manrope, sans-serif; letter-spacing: -.14rem; color: #17233A;
  margin: .65rem 0 .7rem; padding: 0; }
.hero p { max-width: 42rem; margin: 0; color: #667287; font-size: 1.02rem; line-height: 1.65; }
.release { min-width: 170px; border-left: 1px solid #D9E0E9; padding: .2rem 0 .2rem 1.25rem; }
.release span { display: block; color: #8B96A7; font-size: .66rem; text-transform: uppercase; letter-spacing: .08rem; }
.release strong { display: block; color: #273650; font: 700 1.3rem Manrope, sans-serif; margin: .25rem 0 .1rem; }
.release small { color: #99A2AF; font-size: .7rem; }
.q-num { color: #B3BDCA; font: 700 .75rem Manrope, sans-serif; }
.q-title { color: #253249; font: 700 1rem/1.35 Manrope, sans-serif; margin: 1.1rem 0 .35rem; }
.q-text { color: #788395; font-size: .82rem; line-height: 1.55; min-height: 2.6rem; }
.st-key-banner { background: #172640; border-radius: .7rem; padding: 1.4rem 1.65rem; }
.st-key-banner h3 { color: #FFFFFF; font: 700 1.2rem Manrope, sans-serif; margin: .3rem 0 .2rem; padding: 0; }
.st-key-banner p { color: #9EACC0; font-size: .85rem; margin: 0; }
.st-key-banner a, .st-key-banner a span { color: #FFFFFF !important; }
.st-key-banner [data-testid="stPageLink"] a { background: #2864D7; border-radius: .45rem; }
.pill { display: inline-block; padding: .27rem .6rem; border-radius: 1rem; color: #3470D4;
  background: #EAF1FD; font-size: .7rem; font-weight: 700; }
.footer { display: flex; justify-content: space-between; gap: 1rem; margin-top: 2.2rem; padding-top: 1rem;
  border-top: 1px solid #E2E7EE; color: #8B96A6; font-size: .75rem; }

@media (max-width: 780px) {
  .hero { display: block; }
  .hero h1 { font-size: 2.2rem; letter-spacing: -.09rem; }
  .release { display: none; }
  .footer { display: block; }
}
</style>
"""


def inject_css() -> None:
    """Global styles; app.py calls this once per run, before the page."""
    st.markdown(CSS, unsafe_allow_html=True)


def sidebar_extras(as_of: str) -> None:
    """Note and data-freshness line under the page list."""
    with st.sidebar:
        st.markdown(
            '<div class="sidebar-note"><b>Record high, real crisis?</b>'
            "<p>Four questions answered with NY Fed, FRED and SCF 2025 data.</p></div>"
            f'<div class="data-fresh"><i></i>{html.escape(as_of.split(" · ")[0])}</div>',
            unsafe_allow_html=True,
        )


def page_header(title: str, question: str, lede: str) -> None:
    """Eyebrow label (which question this is), title, and a one-line takeaway."""
    st.markdown(
        f'<div class="page-head"><span class="eyebrow">{html.escape(question)}</span>'
        f"<h1>{html.escape(title)}</h1><p>{html.escape(lede)}</p></div>",
        unsafe_allow_html=True,
    )


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


@contextmanager
def panel(kicker: str, title: str, subtitle: str = "", key: str | None = None):
    """White bordered card with an eyebrow, title and subtitle; yields the container."""
    box = st.container(border=True, key=f"panel_{key or _slug(kicker + '_' + title)}")
    with box:
        st.markdown(
            f'<div class="panel-head"><span class="eyebrow">{html.escape(kicker)}</span>'
            f"<h3>{html.escape(title)}</h3>"
            + (f"<p>{html.escape(subtitle)}</p>" if subtitle else "")
            + "</div>",
            unsafe_allow_html=True,
        )
        yield box


def section(kicker: str, title: str, subtitle: str = "") -> None:
    """Eyebrow + heading for a group of panels."""
    st.markdown(
        f'<div class="panel-head" style="margin-top:1.6rem"><span class="eyebrow">{html.escape(kicker)}</span>'
        f"<h3>{html.escape(title)}</h3>" + (f"<p>{html.escape(subtitle)}</p>" if subtitle else "") + "</div>",
        unsafe_allow_html=True,
    )


def callout(label: str, text: str, tone: str = "info") -> None:
    """Short fixed explanation under a chart. `text` may hold <b> tags; it is not user input."""
    st.markdown(f'<div class="callout {tone}"><b>{html.escape(label)}</b><span>{text}</span></div>',
                unsafe_allow_html=True)


def footer() -> None:
    st.markdown(
        '<div class="footer"><span><b>Household debt</b> · NY Fed, FRED and SCF 2025 data</span>'
        "<span>Programming for Data Science final project</span></div>",
        unsafe_allow_html=True,
    )


def kpi(col, label: str, value: str, context: str | None = None,
        spark: pd.Series | None = None, help: str | None = None) -> None:
    """Bordered metric with a neutral context line (no up/down arrow) and
    an optional sparkline of recent history."""
    col.metric(
        label, value, context, delta_color="off", delta_arrow="off", border=True, help=help,
        chart_data=None if spark is None else spark.dropna().tolist(), chart_type="area",
    )


def data_status(as_of: str) -> None:
    """Footer line saying how current the saved data is."""
    st.caption(f":material/database: {as_of}. Refresh with `python scripts/fetch_data.py`.")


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
