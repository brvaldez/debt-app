"""Q1: How much has debt grown, and is it heavier than it looks?"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from debtapp import data, ui
from debtapp.analysis import debt_to_income, growth_table, index_to, peak_and_now, to_real
from debtapp.theme import COLORS, add_event_shading, add_source, style_series

DEBT_TYPES = {
    "mortgage": "Mortgage", "he_revolving": "Home equity", "auto_loan": "Auto",
    "credit_card": "Credit card", "student_loan": "Student", "other": "Other",
}
BASE = "2007-10-01"  # 2007Q4, the debt service ratio's all-time peak

fred = data.get_fred()
nominal = data.get_national_debt()

ui.page_header(
    "How heavy is the debt?",
    "Question 1 · National trends",
    "Debt in dollars is at a record. The share of income people spend paying it is not.",
)

years = sorted({d.year for d in nominal.index})
c1, c2 = st.columns([3, 2])
y0, y1 = c1.select_slider("Years shown", options=years, value=(years[0], years[-1]))
dollars = c2.segmented_control(
    "Dollars", ["Dollars of the day", "Today's dollars"], default="Dollars of the day", key="dollars",
    help="Today's dollars removes inflation: every quarter is restated in the prices of the latest "
         "quarter, using the consumer price index (FRED CPIAUCSL).",
)
real = dollars == "Today's dollars"
window = slice(f"{y0}-01-01", f"{y1}-12-31")
# Every dollar figure on this page reads from `debt`, so the toggle changes all of them.
debt = to_real(nominal, fred["CPIAUCSL"]) if real else nominal
unit = " (today's $)" if real else ""
dti = debt_to_income(nominal["total"], fred["DSPI"])

tds = peak_and_now(fred["TDSP"])
total = peak_and_now(debt["total"])
growth = growth_table(debt, ["total", "credit_card"], BASE, str(debt.index[-1].date()))

c1, c2, c3, c4 = st.columns(4)
card_rate = peak_and_now(fred["TERMCBCCALLNS"])
pop = fred["POPTHM"].reindex(debt.index).ffill()
per_person = 1e12 * debt["total"] / (1000 * pop)
ui.kpi(c1, f"Household debt{unit}", f"${total['now']:.2f}T",
       f"{growth.loc['total', 'pct_change']:+.0f}% since 2007Q4", debt["total"].iloc[-40:],
       help=f"Per US resident: ${per_person.iloc[-1]:,.0f} now vs ${per_person.loc[:BASE].iloc[-1]:,.0f} "
            f"in 2007Q4 (FRED POPTHM).")
ui.kpi(c2, f"Credit card debt{unit}", f"${debt['credit_card'].iloc[-1] * 1000:,.0f}B",
       f"{growth.loc['credit_card', 'pct_change']:+.0f}% since 2007Q4", debt["credit_card"].iloc[-40:])
ui.kpi(c3, "Income spent on debt", f"{tds['now']:.1f}%",
       f"peak {tds['peak']:.1f}% in {ui.quarter_label(tds['peak_date'])}", fred["TDSP"].iloc[-40:],
       help="Debt service ratio (FRED TDSP): required payments as a % of disposable income.")
ui.kpi(c4, "Card interest rate", f"{card_rate['now']:.1f}%",
       f"record {card_rate['peak']:.1f}% in {ui.quarter_label(card_rate['peak_date'])}",
       fred["TERMCBCCALLNS"].iloc[-40:])

# Chart 1: the key comparison, indexed so dollars and ratios share an axis.
with ui.panel("Core comparison", "Owed vs. burden", "Indexed so dollars and ratios share one axis"):
    if y0 > 2007:
        st.caption(f"Indexed to {y0}Q1 because the range starts after 2007.")
    both = pd.concat([debt[["total", "credit_card"]], dti, fred[["TDSP"]]], axis=1, sort=True).loc[window].dropna()
    # If the slider starts after 2007Q4, index to the first year shown instead.
    base = max(pd.Timestamp(BASE), both.index[0])
    indexed = index_to(both, str(base.date()))
    fig = go.Figure()
    for col, name in [("total", f"Total debt{unit or ' ($)'}"), ("credit_card", f"Credit card debt{unit or ' ($)'}"),
                      ("debt_to_income", "Debt / income"), ("TDSP", "Payments / income")]:
        fig.add_scatter(x=indexed.index, y=indexed[col], name=name, mode="lines")
    style_series(fig)
    fig.add_hline(y=100, line_color=COLORS["grid"], line_width=1)
    add_event_shading(fig)
    add_source(fig, "NY Fed Household Debt and Credit Report; FRED (TDSP, DSPI" + (", CPIAUCSL)" if real else ")"))
    fig.update_layout(height=420, yaxis_title="Index (2007Q4 = 100)")
    st.plotly_chart(fig, width="stretch")
    dti_then, dti_now = dti.loc[:BASE].iloc[-1], dti.dropna().iloc[-1]
    chg = growth.loc["total", "pct_change"]
    st.caption(
        f"Since late 2007, debt {'grew' if chg >= 0 else 'fell'} {abs(chg):.0f}%"
        + (" after inflation" if real else " in dollars of the day")
        + f". Measured against income it shrank: debt equalled {100 * dti_then:.0f}% of a year's disposable income "
        f"in 2007Q4 and {100 * dti_now:.0f}% now, and payments fell from {tds['peak']:.1f}% to {tds['now']:.1f}% of income."
    )
    ui.callout("What it means", "Debt is a record in dollars, but it is not heavier than before 2008. "
                                "Incomes grew faster than debt, so debt measured against income, and the "
                                "share of income that payments take, are both below their 2007 levels.")

# Chart 2: composition by type.
with ui.panel("Composition", "What people owe, by type"):
    mode = st.segmented_control("Show as", ["Dollars", "Share of total"], default="Dollars")
    comp = debt[list(DEBT_TYPES)].loc[window].rename(columns=DEBT_TYPES)
    if mode == "Share of total":
        comp = 100 * comp.div(comp.sum(axis=1), axis=0)
    fig = go.Figure()
    for name in comp.columns:
        fig.add_scatter(x=comp.index, y=comp[name], name=name, stackgroup="one", mode="lines", line_width=0.5)
    add_event_shading(fig)
    add_source(fig, "NY Fed Household Debt and Credit Report")
    fig.update_layout(height=400, yaxis_title="% of total" if mode == "Share of total" else f"Trillions of ${unit}")
    st.plotly_chart(fig, width="stretch")

# Chart 3: the burden itself.
with ui.panel("Payment burden", "Share of disposable income spent on debt payments"):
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

ui.data_status(data.data_as_of())
ui.footer()
