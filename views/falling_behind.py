"""Q2: Are more people falling behind?"""

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from debtapp import data, ui
from debtapp.analysis import correlation_matrix, peak_and_now
from debtapp.cleaning import flag_outliers
from debtapp.llm import build_trend_prompt
from debtapp.theme import COLORS, add_event_shading, add_source, style_series

TYPES = {
    "cc": "Credit card", "auto": "Auto", "student_loan": "Student", "mortgage": "Mortgage",
    "heloc": "Home equity", "other": "Other", "all": "All debt",
}

fred, status = data.get_fred()
late = data.get_national_delinq()

ui.page_header(
    "Are more people falling behind?",
    "Question 2 · Delinquency",
    "It depends on who you ask. Two respected measures of card delinquency tell different stories.",
)

ny = peak_and_now(late["cc"])
bank = peak_and_now(fred["DRCCLACBS"])
all_late = peak_and_now(late["all"])

c1, c2, c3 = st.columns(3)
ui.kpi(c1, "Cards 90+ days late (NY Fed)", f"{ny['now']:.1f}%",
       f"peak {ny['peak']:.1f}% in {ui.quarter_label(ny['peak_date'])}", late["cc"].iloc[-40:],
       help="Share of all credit card balances in Equifax files that are 90+ days past due.")
ui.kpi(c2, "Cards 30+ days late (banks)", f"{bank['now']:.2f}%",
       f"peak {bank['peak']:.2f}% in {ui.quarter_label(bank['peak_date'])}", fred["DRCCLACBS"].iloc[-40:],
       help="FRED DRCCLACBS: delinquency rate on credit card loans at US commercial banks.")
ui.kpi(c3, "All debt 90+ days late", f"{all_late['now']:.1f}%",
       f"peak {all_late['peak']:.1f}% in {ui.quarter_label(all_late['peak_date'])}", late["all"].iloc[-40:])

# Chart 1: delinquency by type, with outlier quarters marked.
st.subheader("Share of each debt type that is 90+ days late")
picked = st.multiselect(
    "Debt types", list(TYPES), default=["cc", "auto", "student_loan", "mortgage"],
    format_func=TYPES.get,
)
if not picked:
    st.warning("Pick at least one debt type to draw the chart.", icon=":material/warning:")
else:
    fig = go.Figure()
    for col in picked:
        fig.add_scatter(x=late.index, y=late[col], name=TYPES[col], mode="lines")
    style_series(fig)
    for col in picked:
        flags = flag_outliers(late[col])
        if flags.any():
            fig.add_scatter(
                x=late.index[flags], y=late.loc[flags, col], mode="markers", showlegend=False,
                name=f"{TYPES[col]} outlier",
                marker={"size": 11, "symbol": "circle-open", "color": COLORS["risk"], "line": {"width": 2}},
            )
    add_event_shading(fig)
    add_source(fig, "NY Fed Household Debt and Credit Report")
    fig.update_layout(height=420, yaxis_title="% of balance 90+ days late")
    st.plotly_chart(fig, width="stretch")
    st.caption("Red circles mark outlier quarters: a jump more than 3 standard deviations from the usual "
               "quarter-to-quarter change.")

# Chart 2: the two measures side by side.
st.subheader("Two measures of card delinquency")
left, right = st.columns(2)
for col, series, title, src, color in [
    (left, late["cc"], "NY Fed: card balances 90+ days late", "NY Fed / Equifax", COLORS["risk"]),
    (right, fred["DRCCLACBS"].dropna(), "Banks: card loans 30+ days late", "FRED (DRCCLACBS)",
     COLORS["primary"]),
]:
    pn = peak_and_now(series)
    fig = go.Figure(go.Scatter(x=series.index, y=series, mode="lines", showlegend=False, name=title,
                               line={"color": color, "width": 2.5}))
    fig.add_scatter(x=[pn["peak_date"], pn["now_date"]], y=[pn["peak"], pn["now"]], mode="markers+text",
                    text=[f"peak {pn['peak']:.1f}%", f"now {pn['now']:.1f}%"], textposition="top center",
                    marker={"size": 9, "color": [COLORS["slate"], COLORS["accent"]]}, showlegend=False)
    add_event_shading(fig, labels=False)
    add_source(fig, src)
    fig.update_layout(title=title, height=340, yaxis_title="%", yaxis_range=[0, pn["peak"] * 1.15])
    col.plotly_chart(fig, width="stretch")

with st.container(border=True):
    st.markdown("**:material/balance: Why they disagree**")
    st.markdown(
        f"The NY Fed number is at **{ny['pct_of_peak']:.0f}% of its worst level**; the bank number is at "
        f"**{bank['pct_of_peak']:.0f}% of its worst**. Banks charge off bad card loans after about six "
        "months, so seriously late balances leave their books and the rate resets. The NY Fed counts every "
        "lender in Equifax credit files and keeps late balances in the total longer. The bank rate tracks "
        "fresh trouble; the NY Fed rate shows how much debt is stuck in trouble."
    )

# Chart 3: what moves together.
st.subheader("What moves together?")
joined = late[["cc", "auto", "student_loan", "mortgage"]].join(
    fred[["DRCCLACBS", "UNRATE", "TERMCBCCALLNS", "TDSP"]], how="inner"
).dropna()
labels = {**TYPES, "DRCCLACBS": "Bank card late", "UNRATE": "Unemployment",
          "TERMCBCCALLNS": "Card rate", "TDSP": "Debt payments / income"}
corr = correlation_matrix(joined, list(joined.columns)).rename(index=labels, columns=labels)
fig = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, aspect="auto",
                color_continuous_scale=[COLORS["primary"], "#FFFFFF", COLORS["risk"]])
fig.update_layout(height=520, hovermode="closest", coloraxis_colorbar={"title": "r"},
                  margin={"l": 170, "b": 120, "t": 24}, xaxis_tickangle=-35)
st.plotly_chart(fig, width="stretch")
st.caption(f"Pearson correlation over {len(joined)} quarters ({ui.quarter_label(joined.index[0])} to "
           f"{ui.quarter_label(joined.index[-1])}). Red means the two rise together, blue means one rises "
           "as the other falls. Source: NY Fed, FRED.")

ui.data_quality(late[list(TYPES)], TYPES)

ui.ai_box(
    build_trend_prompt({
        "NY Fed card balances 90+ days late now, %": round(ny["now"], 2),
        "NY Fed measure peak": f"{ny['peak']:.2f}% in {ui.quarter_label(ny['peak_date'])}",
        "bank card loans 30+ days late now, %": round(bank["now"], 2),
        "bank measure peak": f"{bank['peak']:.2f}% in {ui.quarter_label(bank['peak_date'])}",
        "all household debt 90+ days late now, %": round(all_late["now"], 2),
        "student loans 90+ days late now, %": round(late["student_loan"].iloc[-1], 2),
        "why the card measures differ": "banks charge off bad loans; the NY Fed keeps them in the total",
    }),
    cache_key="q2_delinquency",
)
ui.data_status(status)
