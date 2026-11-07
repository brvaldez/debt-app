"""Home: the story, how to use the app, data sources."""

import streamlit as st

from debtapp import data, ui
from debtapp.analysis import peak_and_now

fred, status = data.get_fred()
debt = data.get_national_debt()
delinq = data.get_national_delinq()

st.caption("Programming for Data Science · Final project")
st.title("Household debt: record high, real crisis?")
st.markdown(
    "<p style='font-size:1.15rem;color:#475569;max-width:52rem'>"
    "Americans owe more than ever. This app checks whether that is actually a problem: "
    "how heavy the debt is relative to income, who is falling behind, what drives it, "
    "and which states feel it most. Then you can see where you stand.</p>",
    unsafe_allow_html=True,
)

total = peak_and_now(debt["total"])
cards = peak_and_now(debt["credit_card"])
cc_late = peak_and_now(delinq["cc"])
last_q = ui.quarter_label(total["now_date"])

c1, c2, c3 = st.columns(3)
pre_crisis = debt["total"].loc[:"2008-07-01"].iloc[-1]
ui.kpi(c1, "Household debt", f"${total['now']:.2f}T",
       f"{100 * (total['now'] / pre_crisis - 1):+.0f}% vs. 2008Q3 · {last_q}", debt["total"].iloc[-40:])
ui.kpi(c2, "Credit card debt", f"${cards['now'] * 1000:,.0f}B",
       "record high" if cards["now"] >= cards["peak"]
       else f"peak ${cards['peak'] * 1000:,.0f}B in {ui.quarter_label(cards['peak_date'])}",
       debt["credit_card"].iloc[-40:])
ui.kpi(c3, "Card balances 90+ days late", f"{cc_late['now']:.1f}%",
       f"peak {cc_late['peak']:.1f}% in {ui.quarter_label(cc_late['peak_date'])}", delinq["cc"].iloc[-40:])

st.subheader("Four questions, one page each")
q1, q2 = st.columns(2)
q3, q4 = st.columns(2)
for col, page, icon, title, text in [
    (q1, "views/national_trends.py", ":material/trending_up:", "1. How heavy is the debt?",
     "Dollars owed against the share of income going to payments."),
    (q2, "views/falling_behind.py", ":material/warning:", "2. Are more people falling behind?",
     "Delinquency by debt type, and two measures that disagree."),
    (q3, "views/what_drives.py", ":material/insights:", "3. What drives delinquency?",
     "A regression on interest rates, unemployment and payment burden."),
    (q4, "views/state_profiles.py", ":material/map:", "4. Which states are stretched?",
     "K-Means groups the 50 states and DC by their debt profile."),
]:
    with col.container(border=True):
        st.markdown(f"**{title}**")
        st.caption(text)
        st.page_link(page, label="Open", icon=icon)

with st.container(border=True):
    st.markdown("**:material/person_search: Where do you stand?**")
    st.caption("Type in your own numbers and compare yourself with 4,360 surveyed US households.")
    st.page_link("views/where_you_stand.py", label="Try it", icon=":material/arrow_forward:")

st.subheader("Data sources")
st.markdown(
    "| Source | What | Format |\n|---|---|---|\n"
    "| [FRED API](https://fred.stlouisfed.org/docs/api/fred/), St. Louis Fed | Consumer credit, debt service ratios, "
    "bank delinquency rates, card interest rate, unemployment, Fed funds rate | JSON API |\n"
    "| [NY Fed Household Debt and Credit Report](https://www.newyorkfed.org/microeconomics/hhdc) | "
    "Debt by type and 90+ day delinquency, national (quarterly) and by state (yearly) | XLSX |\n"
    "| [Survey of Consumer Finances 2025](https://www.federalreserve.gov/econres/scfindex.htm), Fed Board | "
    "Debt, income and late payments for 4,360 households | CSV |"
)
ui.data_status(status)
st.info(ui.DISCLAIMER, icon=":material/info:")
