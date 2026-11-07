"""Q1: How much has debt grown, and is it heavier than it looks?"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from debtapp import data, ui
from debtapp.analysis import growth_table, index_to, peak_and_now
from debtapp.llm import build_trend_prompt
from debtapp.theme import COLORS, add_event_shading, add_source, style_series

DEBT_TYPES = {
    "mortgage": "Mortgage", "he_revolving": "Home equity", "auto_loan": "Auto",
    "credit_card": "Credit card", "student_loan": "Student", "other": "Other",
}
BASE = "2007-10-01"  # 2007Q4, the debt service ratio's all-time peak

fred, status = data.get_fred()
debt = data.get_national_debt()

ui.page_header(
    "How heavy is the debt?",
    "Question 1 · National trends",
    "Debt in dollars is at a record. The share of income people spend paying it is not.",
)

years = sorted({d.year for d in debt.index})
y0, y1 = st.select_slider("Years shown", options=years, value=(years[0], years[-1]))
window = slice(f"{y0}-01-01", f"{y1}-12-31")

tds = peak_and_now(fred["TDSP"])
total = peak_and_now(debt["total"])
growth = growth_table(debt, ["total", "credit_card"], BASE, str(debt.index[-1].date()))

c1, c2, c3, c4 = st.columns(4)
card_rate = peak_and_now(fred["TERMCBCCALLNS"])
ui.kpi(c1, "Household debt", f"${total['now']:.2f}T",
       f"{growth.loc['total', 'pct_change']:+.0f}% since 2007Q4", debt["total"].iloc[-40:])
ui.kpi(c2, "Credit card debt", f"${debt['credit_card'].iloc[-1] * 1000:,.0f}B",
       f"{growth.loc['credit_card', 'pct_change']:+.0f}% since 2007Q4", debt["credit_card"].iloc[-40:])
ui.kpi(c3, "Income spent on debt", f"{tds['now']:.1f}%",
       f"peak {tds['peak']:.1f}% in {ui.quarter_label(tds['peak_date'])}", fred["TDSP"].iloc[-40:],
       help="Debt service ratio (FRED TDSP): required payments as a % of disposable income.")
ui.kpi(c4, "Card interest rate", f"{card_rate['now']:.1f}%",
       f"record {card_rate['peak']:.1f}% in {ui.quarter_label(card_rate['peak_date'])}",
       fred["TERMCBCCALLNS"].iloc[-40:])

# Chart 1: the key comparison, indexed so dollars and ratios share an axis.
st.subheader("Owed vs. burden, indexed to 2007Q4 = 100")
if y0 > 2007:
    st.caption(f"Indexed to {y0}Q1 because the range starts after 2007.")
both = pd.concat([debt[["total", "credit_card"]], fred[["TDSP"]]], axis=1, sort=True).loc[window].dropna()
# If the slider starts after 2007Q4, index to the first year shown instead.
base = max(pd.Timestamp(BASE), both.index[0])
indexed = index_to(both, str(base.date()))
fig = go.Figure()
for col, name in [("total", "Total debt ($)"), ("credit_card", "Credit card debt ($)"),
                  ("TDSP", "Income spent on debt payments")]:
    fig.add_scatter(x=indexed.index, y=indexed[col], name=name, mode="lines")
style_series(fig)
fig.add_hline(y=100, line_color=COLORS["grid"], line_width=1)
add_event_shading(fig)
add_source(fig, "NY Fed Household Debt and Credit Report; FRED (TDSP)")
fig.update_layout(height=420, yaxis_title="Index (2007Q4 = 100)")
st.plotly_chart(fig, width="stretch")
st.caption(
    f"Debt has grown {growth.loc['total', 'pct_change']:.0f}% since late 2007, but incomes grew faster "
    f"and rates were low for years, so the payment burden fell from {tds['peak']:.1f}% to {tds['now']:.1f}% of income."
)

# Chart 2: composition by type.
st.subheader("What people owe, by type")
mode = st.segmented_control("Show as", ["Dollars", "Share of total"], default="Dollars")
comp = debt[list(DEBT_TYPES)].loc[window].rename(columns=DEBT_TYPES)
if mode == "Share of total":
    comp = 100 * comp.div(comp.sum(axis=1), axis=0)
fig = go.Figure()
for name in comp.columns:
    fig.add_scatter(x=comp.index, y=comp[name], name=name, stackgroup="one", mode="lines", line_width=0.5)
add_event_shading(fig)
add_source(fig, "NY Fed Household Debt and Credit Report")
fig.update_layout(height=400, yaxis_title="% of total" if mode == "Share of total" else "Trillions of $")
st.plotly_chart(fig, width="stretch")

# Chart 3: the burden itself.
st.subheader("Share of disposable income spent on debt payments")
burden = fred[["TDSP", "CDSP"]].loc[window].dropna()
fig = go.Figure()
fig.add_scatter(x=burden.index, y=burden["TDSP"], name="All household debt", mode="lines")
fig.add_scatter(x=burden.index, y=burden["CDSP"], name="Consumer debt only (no mortgages)", mode="lines")
style_series(fig)
add_event_shading(fig)
add_source(fig, "FRED (TDSP, CDSP)")
fig.update_layout(height=380, yaxis_title="% of disposable income")
st.plotly_chart(fig, width="stretch")

ui.data_quality(
    pd.concat([debt[["total", "credit_card"]], fred[["TDSP", "CDSP", "REVOLSL"]]], axis=1, sort=True).loc["2003":],
    {"total": "Total debt ($T)", "credit_card": "Card debt ($T)", "REVOLSL": "Revolving credit ($M)"},
)

ui.ai_box(
    build_trend_prompt({
        "total household debt now, trillions $": round(total["now"], 2),
        "total debt change since 2007Q4, %": round(growth.loc["total", "pct_change"], 1),
        "credit card debt change since 2007Q4, %": round(growth.loc["credit_card", "pct_change"], 1),
        "share of income spent on debt payments now, %": round(tds["now"], 1),
        "share of income spent on debt payments at 2007Q4 peak, %": round(tds["peak"], 1),
        "credit card interest rate now, %": round(card_rate["now"], 1),
    }),
    cache_key="q1_trends",
)
ui.data_status(status)
