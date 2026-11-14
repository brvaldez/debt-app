"""Home: the story at a glance, then a door to each question."""

import plotly.graph_objects as go
import streamlit as st

from debtapp import data, ui
from debtapp.analysis import peak_and_now, record_status
from debtapp.theme import COLORS

DEBT_TYPES = {
    "mortgage": "Mortgage", "he_revolving": "Home equity", "auto_loan": "Auto",
    "student_loan": "Student", "credit_card": "Credit card", "other": "Other",
}
LATE_TYPES = {"cc": "Credit card", "student_loan": "Student", "auto": "Auto", "mortgage": "Mortgage"}
PERIODS = {"1Y": 5, "5Y": 21, "All": None}  # quarters shown, counting the latest

fred = data.get_fred()
debt = data.get_national_debt()
delinq = data.get_national_delinq()
panel = data.get_state_panel()
us = data.get_state_us_total()

total = peak_and_now(debt["total"])
cards = peak_and_now(debt["credit_card"])
cc_late = peak_and_now(delinq["cc"])
tds = peak_and_now(fred["TDSP"])
last_q = ui.quarter_label(total["now_date"])
tds_from = fred["TDSP"].dropna().index[0].year  # the ratio's history starts here, so "peak" means since then

# The headline follows the data: debt is only "at a record" in the quarter it sets one.
status = record_status(debt["total"])
headline = {"at": "Debt is at a record.", "near": "Debt is near a record.", "below": "Debt is below its record."}[status]
opener = ("In dollars, Americans owe more than ever." if status == "at" else
          f"In dollars, Americans owe ${total['now']:.2f} trillion, {100 - total['pct_of_peak']:.1f}% below the "
          f"record set in {ui.quarter_label(total['peak_date'])}.")

st.markdown(
    f"""<div class="hero"><div><span class="eyebrow">US household debt · final project</span>
    <h1>{headline}<br>Is it a crisis?</h1>
    <p>{opener} This app checks whether that is actually a problem: how heavy the
    debt is relative to income, who is falling behind, what drives it, and which states feel it most.
    Then you can see where you stand.</p></div>
    <div class="release"><span>Latest data</span><strong>{last_q}</strong>
    <small>NY Fed · FRED · SCF 2025</small></div></div>""",
    unsafe_allow_html=True,
)

c1, c2, c3, c4 = st.columns(4)
pre_crisis = debt["total"].loc[:"2007-10-01"].iloc[-1]  # 2007Q4, the same baseline as the National trends page
ui.kpi(c1, "Household debt", f"${total['now']:.2f}T",
       f"{100 * (total['now'] / pre_crisis - 1):+.0f}% vs. 2007Q4 · {last_q}", debt["total"].iloc[-40:],
       help="In dollars of the day, not adjusted for inflation. The National trends page has the adjusted view.")
ui.kpi(c2, "Credit card debt", f"${cards['now'] * 1000:,.0f}B",
       "record high" if cards["now"] >= cards["peak"]
       else f"peak ${cards['peak'] * 1000:,.0f}B in {ui.quarter_label(cards['peak_date'])}",
       debt["credit_card"].iloc[-40:])
ui.kpi(c3, "Card balances 90+ days late", f"{cc_late['now']:.1f}%",
       f"peak {cc_late['peak']:.1f}% in {ui.quarter_label(cc_late['peak_date'])}", delinq["cc"].iloc[-40:],
       help=f"NY Fed national report, {last_q}: share of all card balances that are 90 or more days late.")
ui.kpi(c4, "Income spent on debt", f"{tds['now']:.1f}%",
       f"high since {tds_from}: {tds['peak']:.1f}% in {ui.quarter_label(tds['peak_date'])}",
       fred["TDSP"].iloc[-40:],
       help=f"Debt service ratio (FRED TDSP): required payments as a % of disposable income. "
            f"The saved series starts in {tds_from}.")

left, right = st.columns([1.75, 1], gap="medium")
with left, ui.panel("National trend", "Total household debt", "Outstanding balance, all debt types"):
    period = st.segmented_control("Period", list(PERIODS), default="5Y", key="home_period",
                                  label_visibility="collapsed") or "5Y"
    n = PERIODS[period]
    s = debt["total"] if n is None else debt["total"].iloc[-n:]
    fig = go.Figure(go.Scatter(
        x=s.index, y=s, mode="lines", name="Household debt", fill="tozeroy",
        line={"color": COLORS["primary"], "width": 3}, fillcolor="rgba(40,100,215,.10)",
        hovertemplate="$%{y:.2f}T<extra></extra>",
    ))
    fig.update_layout(height=300, showlegend=False, margin={"t": 16, "b": 32},
                      yaxis={"title": "$ trillions", "rangemode": "tozero"})
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.caption("Source: NY Fed Household Debt and Credit Report")

with right, ui.panel("Composition", "What people owe", f"Share of total household debt, {last_q}"):
    latest = debt[list(DEBT_TYPES)].iloc[-1].rename(DEBT_TYPES)
    fig = go.Figure(go.Pie(
        labels=latest.index, values=latest.values, hole=0.63, sort=False, textinfo="none",
        marker={"colors": [COLORS[c] for c in ("primary", "secondary", "teal", "violet", "risk", "slate")],
                "line": {"color": "#FFFFFF", "width": 2}},
        hovertemplate="%{label}: $%{value:.2f}T (%{percent:.1%})<extra></extra>",
    ))
    fig.add_annotation(text=f"<b>${total['now']:.2f}T</b><br>total", showarrow=False,
                       font={"size": 14, "color": COLORS["text"]})
    fig.update_layout(height=250, hovermode="closest", margin={"t": 8, "b": 8, "l": 0, "r": 0},
                      legend={"orientation": "v", "y": 0.5, "yanchor": "middle", "x": 1.02})
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    ui.callout("Key context", "Mortgages are most of what people owe. Credit cards are a small slice, "
                              "but they carry the highest rates and the highest share of late balances.")

left, right = st.columns(2, gap="medium")
with left, ui.panel("Stress signal", "Who's falling behind?", "% of balance 90+ days late, last 16 quarters"):
    kind = st.segmented_control("Debt type", list(LATE_TYPES), default="cc", format_func=LATE_TYPES.get,
                                key="home_late", label_visibility="collapsed") or "cc"
    s = delinq[kind].dropna().iloc[-16:]
    fig = go.Figure(go.Bar(
        x=[ui.quarter_label(d) for d in s.index], y=s.values,
        marker_color=["#DFE5ED"] * (len(s) - 1) + [COLORS["risk"]],
        hovertemplate="%{x}: %{y:.1f}%<extra></extra>",
    ))
    fig.update_layout(height=260, showlegend=False, hovermode="closest", margin={"t": 16, "b": 32},
                      yaxis_title="% late", xaxis={"tickangle": -45, "ticks": ""})
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.caption("Source: NY Fed Household Debt and Credit Report. Latest quarter in coral.")

year = panel.index.get_level_values("year").max()
with right, ui.panel("State snapshot", "Where debt is stretched", f"Highest card delinquency, Q4 {year}"):
    states = panel.xs(year, level="year")["creditcard_delinq"].dropna()
    top = states.sort_values(ascending=False).head(5)[::-1]
    us_rate = us.loc[year, "creditcard_delinq"]
    fig = go.Figure(go.Bar(
        x=top.values, y=top.index, orientation="h", marker_color=COLORS["risk"],
        text=[f"{v:.1f}%" for v in top.values], textposition="outside", hoverinfo="skip",
    ))
    fig.add_vline(x=us_rate, line_dash="dash", line_color=COLORS["slate"],
                  annotation_text=f"US {us_rate:.1f}%", annotation_position="top")
    fig.update_layout(height=300, showlegend=False, hovermode="closest", margin={"t": 32, "b": 32},
                      xaxis={"title": "% of card balances 90+ days late", "range": [0, top.max() * 1.2]})
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.caption(f"Source: NY Fed state-level file, a Q4 {year} snapshot. Its US figure ({us_rate:.1f}%) is older "
               f"than the {last_q} national figure at the top of the page ({cc_late['now']:.1f}%).")

st.markdown('<div class="panel-head" style="margin-top:2rem"><span class="eyebrow">Go deeper</span>'
            "<h3>Four questions, one page each</h3>"
            "<p>Each page answers one question with charts you can change.</p></div>",
            unsafe_allow_html=True)
cols = st.columns(4)
for col, num, page, icon, title, text in [
    (cols[0], "01", "views/national_trends.py", ":material/trending_up:", "How heavy is the debt?",
     "Dollars owed against the share of income going to payments."),
    (cols[1], "02", "views/falling_behind.py", ":material/warning:", "Are more people falling behind?",
     "Delinquency by debt type, and two measures that disagree."),
    (cols[2], "03", "views/what_drives.py", ":material/insights:", "What drives delinquency?",
     "A regression on interest rates, unemployment and payment burden."),
    (cols[3], "04", "views/state_profiles.py", ":material/map:", "Which states are stretched?",
     "K-Means groups the states by their debt and delinquency profile."),
]:
    with col.container(border=True, key=f"card_q{num}"):
        st.markdown(f'<div class="q-num">{num}</div><div class="q-title">{title}</div>'
                    f'<div class="q-text">{text}</div>', unsafe_allow_html=True)
        st.page_link(page, label="Open", icon=icon)

with st.container(key="banner"):
    text, link = st.columns([3, 1], vertical_alignment="center")
    text.markdown('<span class="eyebrow">Personal debt checkup</span><h3>Where do you stand?</h3>'
                  "<p>List your debts and monthly budget: get a payoff plan and see how you compare with "
                  "households in your age group (2025 Survey of Consumer Finances). Nothing is saved.</p>", unsafe_allow_html=True)
    link.page_link("views/where_you_stand.py", label="Try it", icon=":material/arrow_forward:")

ui.data_status(data.data_as_of())
st.info(ui.DISCLAIMER, icon=":material/info:")
ui.footer()
