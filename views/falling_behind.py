"""Q2: Are more people falling behind?"""

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from debtapp import data, ui
from debtapp.analysis import correlation_matrix, peak_and_now
from debtapp.cleaning import flag_outliers
from debtapp.theme import COLORS, add_event_shading, add_source, style_series

TYPES = {
    "cc": "Credit card", "auto": "Auto", "student_loan": "Student", "mortgage": "Mortgage",
    "heloc": "Home equity", "other": "Other", "all": "All debt",
}

fred = data.get_fred()
late = data.get_national_delinq()

ui.page_header(
    "Are more people falling behind?",
    "Question 2 · Delinquency",
    "It depends on the measure. Two respected measures of card delinquency count different things "
    "and tell different stories.",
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
with ui.panel("Long-run signal", "Share of each debt type that is 90+ days late"):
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
        st.caption("Open circles mark outlier quarters: a jump more than 3 standard deviations from the usual "
                   "quarter-to-quarter change."
                   + (" The student loan outliers are policy events, not sudden changes in borrowers: the 2020 "
                      "payment pause, the 2022 reset that marked defaulted loans current, and late loans returning "
                      "to credit reports in 2025." if "student_loan" in picked else ""))

# Chart 2: the two measures side by side.
ui.section("Two measures", "Two measures of card delinquency",
           "Different definitions: balances 90+ days late at every lender vs. loans 30+ days late at banks")
left, right = st.columns(2, gap="medium")
# `dec`: decimals, matching each measure's KPI card above.
for col, series, kicker, title, src, color, dec in [
    (left, late["cc"], "NY Fed measure", "Card balances 90+ days late", "NY Fed / Equifax", COLORS["risk"], 1),
    (right, fred["DRCCLACBS"].dropna(), "Bank measure", "Card loans 30+ days late", "FRED (DRCCLACBS)",
     COLORS["primary"], 2),
]:
    pn = peak_and_now(series)
    fig = go.Figure(go.Scatter(x=series.index, y=series, mode="lines", showlegend=False, name=title,
                               line={"color": color, "width": 2.5}))
    fig.add_scatter(x=[pn["peak_date"], pn["now_date"]], y=[pn["peak"], pn["now"]], mode="markers+text",
                    text=[f"peak {pn['peak']:.{dec}f}%", f"now {pn['now']:.{dec}f}%"], textposition="top center",
                    marker={"size": 9, "color": [COLORS["slate"], COLORS["accent"]]}, showlegend=False)
    add_event_shading(fig, labels=False)
    add_source(fig, src)
    fig.update_layout(height=320, yaxis_title="%", yaxis_range=[0, pn["peak"] * 1.15], margin={"t": 24})
    with col, ui.panel(kicker, title):
        st.plotly_chart(fig, width="stretch")

ui.callout(
    "Why they disagree",
    "They do not count the same thing. The NY Fed number is the share of card balances 90 or more days late "
    "at every lender; the bank number is the share of card loans 30 or more days late at commercial banks. "
    f"The NY Fed number is at <b>{ny['pct_of_peak']:.0f}% of its worst level</b>; the bank number is at "
    f"<b>{bank['pct_of_peak']:.0f}% of its worst</b>. Banks charge off bad card loans after about six "
    "months, so seriously late balances leave their books and the rate resets. The NY Fed counts every "
    "lender in Equifax credit files and keeps late balances in the total longer. The bank rate tracks "
    "fresh trouble; the NY Fed rate shows how much debt is stuck in trouble.",
    tone="warning",
)

# Chart 3: what moves together.
with ui.panel("Co-movement", "What moves together?", "Correlation between delinquency and its likely drivers"):
    joined = late[["cc", "auto", "student_loan", "mortgage"]].join(
        fred[["DRCCLACBS", "UNRATE", "TERMCBCCALLNS", "TDSP"]], how="inner"
    ).dropna()
    labels = {**TYPES, "DRCCLACBS": "Bank card late", "UNRATE": "Unemployment",
              "TERMCBCCALLNS": "Card rate", "TDSP": "Debt payments / income"}
    basis = st.segmented_control("Correlate", ["Levels", "Quarterly changes"], default="Levels",
                                 key="corr_basis", label_visibility="collapsed") or "Levels"
    used = joined if basis == "Levels" else joined.diff().dropna()
    corr = correlation_matrix(used, list(used.columns)).rename(index=labels, columns=labels)
    fig = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, aspect="auto",
                    color_continuous_scale=[COLORS["primary"], "#FFFFFF", COLORS["risk"]])
    fig.update_layout(height=520, hovermode="closest", coloraxis_colorbar={"title": "r"},
                      margin={"l": 170, "b": 120, "t": 24}, xaxis_tickangle=-35)
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Pearson correlation over {len(used)} quarters ({ui.quarter_label(used.index[0])} to "
               f"{ui.quarter_label(used.index[-1])}). Red means the two rise together, blue means one rises "
               "as the other falls. Levels that drift the same way for years correlate strongly even when "
               "unrelated; quarterly changes are the stricter test. Source: NY Fed, FRED.")

ui.data_quality(late[list(TYPES)], TYPES)

ui.data_status(data.data_as_of())
ui.footer()
