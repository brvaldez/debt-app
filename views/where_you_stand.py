"""Where do you stand? Compare your own debt with SCF peers and your state."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from debtapp import data, llm, ui
from debtapp.config import AGECL_LABELS
from debtapp.payoff import months_to_payoff
from debtapp.scf import age_to_agecl, peer_percentiles, weighted_share
from debtapp.theme import COLORS

fred = data.get_fred()
scf = data.get_scf()
panel = data.get_state_panel()
us = data.get_state_us_total()

latest = panel.index.get_level_values("year").max()
states = panel.xs(latest, level="year").dropna(subset=["creditcard", "creditcard_delinq"])
card_rate = float(fred["TERMCBCCALLNS"].dropna().iloc[-1])

ui.page_header(
    "Where do you stand?",
    "Your turn",
    "Enter your numbers to see how you compare with 4,360 surveyed US households your age and with your state.",
)
ui.data_status(data.data_as_of())
st.info(f"{ui.DISCLAIMER} Your numbers are sent to Groq only if you ask for the AI read, and are never saved.",
        icon=":material/info:")

with st.form("profile"):
    st.markdown("**Your numbers** (the defaults are a made-up example)")
    a, b, c = st.columns(3)
    age = a.number_input("Age", 18, 95, 30, key="age")
    income = b.number_input("Annual household income ($)", 0, 5_000_000, 60_000, step=1_000, key="income")
    state = c.selectbox("State", sorted(states.index), index=sorted(states.index).index("FL"), key="state")
    a, b, c = st.columns(3)
    cc = a.number_input("Credit card balance ($)", 0, 1_000_000, 5_000, step=100, key="cc")
    apr = b.number_input("Card interest rate (APR %)", 0.0, 40.0, round(card_rate, 1), step=0.1, key="apr",
                         help=f"Default is today's US average for accounts paying interest ({card_rate:.1f}%, FRED).")
    payment = c.number_input("Monthly card payment ($)", 0, 100_000, 150, step=10, key="payment")
    a, b, c = st.columns(3)
    student = a.number_input("Student loans ($)", 0, 2_000_000, 25_000, step=1_000, key="student")
    auto = b.number_input("Auto loans ($)", 0, 1_000_000, 15_000, step=1_000, key="auto")
    mortgage = c.number_input("Mortgage ($)", 0, 10_000_000, 0, step=5_000, key="mortgage")
    submitted = st.form_submit_button("Compare me", icon=":material/compare_arrows:", key="submit", type="primary")

if submitted:
    st.session_state["my_numbers"] = dict(age=age, income=income, state=state, cc=cc, apr=apr, payment=payment,
                                       student=student, auto=auto, mortgage=mortgage)
    st.session_state.pop("ai_personal", None)
if "my_numbers" not in st.session_state:
    st.caption("Press **Compare me** to see your results.")
    st.stop()

p = st.session_state["my_numbers"]
total = p["cc"] + p["student"] + p["auto"] + p["mortgage"]
group = age_to_agecl(p["age"])
age_label = AGECL_LABELS[group].lower()
pct = peer_percentiles(scf, p["age"], p["income"], p["cc"], total)
peers = scf[scf["AGECL"] == group]

st.subheader(f"You vs. households aged {age_label}")
c1, c2, c3 = st.columns(3)
if pct["debt_to_income"] is None:
    c1.warning("Enter an income above $0 to compute debt-to-income.", icon=":material/warning:")
else:
    ui.kpi(c1, "Debt-to-income", f"{total / p['income']:.2f}x",
           f"higher than {pct['debt_to_income']:.0f}% of peers")
ui.kpi(c2, "Credit card balance", f"${p['cc']:,.0f}", f"higher than {pct['credit_card']:.0f}% of peers")
ui.kpi(c3, "Total debt", f"${total:,.0f}", f"higher than {pct['total_debt']:.0f}% of peers")

late_share = weighted_share(scf, "LATE60", scf["AGECL"] == group)
st.caption(f"{100 * late_share:.1f}% of households aged {age_label} were 60+ days late on a payment in the "
           "past year (SCF 2025, weighted).")

if pct["debt_to_income"] is not None:
    ratios = peers["DEBT2INC"].to_numpy()
    cap = float(np.quantile(ratios, 0.99))
    you = total / p["income"]
    counts, edges = np.histogram(np.clip(ratios, 0, cap), bins=40, weights=peers["WGT"])
    fig = go.Figure(go.Bar(x=(edges[:-1] + edges[1:]) / 2, y=100 * counts / counts.sum(),
                           marker_color=COLORS["primary"], opacity=0.75, name="Peers",
                           hovertemplate="debt/income %{x:.2f}: %{y:.1f}% of peers<extra></extra>"))
    fig.add_vline(x=min(you, cap), line_color=COLORS["accent"], line_width=3,
                  annotation_text=f"You: {you:.2f}x" + (" (off the chart)" if you > cap else ""),
                  annotation_position="top right", annotation_font_color=COLORS["accent"])
    fig.update_layout(title=f"Debt-to-income of households aged {age_label}", height=340, hovermode="closest",
                      xaxis_title="Total debt / annual income (top 1% clipped)", yaxis_title="% of households",
                      bargap=0.05)
    st.plotly_chart(fig, width="stretch")

left, right = st.columns(2)
with left:
    st.subheader(f"Your state: {p['state']}")
    srow, urow = states.loc[p["state"]], us.loc[latest]
    k1, k2 = st.columns(2)
    ui.kpi(k1, "Card debt per person", f"${srow['creditcard']:,.0f}", f"US ${urow['creditcard']:,.0f} · {latest}")
    ui.kpi(k2, "Card balances 90+ days late", f"{srow['creditcard_delinq']:.1f}%",
           f"US {urow['creditcard_delinq']:.1f}% · {latest}")
with right:
    st.subheader("Paying off your card")
    payoff = months_to_payoff(p["cc"], p["apr"], p["payment"])
    if p["cc"] == 0:
        st.success("No card balance, nothing to pay off.", icon=":material/check_circle:")
    elif payoff is None:
        st.warning(f"At ${p['payment']:,.0f} a month the balance never gets paid off: the interest alone is "
                   f"about ${p['cc'] * p['apr'] / 1200:,.0f} a month.", icon=":material/warning:")
    else:
        months, interest = payoff
        k1, k2 = st.columns(2)
        ui.kpi(k1, "Time to pay off", f"{months // 12}y {months % 12}m", f"at ${p['payment']:,.0f}/month")
        ui.kpi(k2, "Interest paid", f"${interest:,.0f}", f"{100 * interest / p['cc']:.0f}% of the balance")

profile = {
    "age group": age_label,
    "annual income $": p["income"],
    "credit card balance $": p["cc"], "card APR %": p["apr"], "monthly card payment $": p["payment"],
    "student loans $": p["student"], "auto loans $": p["auto"], "mortgage $": p["mortgage"],
    "debt-to-income ratio (total debt / income)": None if p["income"] <= 0 else round(total / p["income"], 2),
    "% of same-age peers whose debt-to-income is lower than yours":
        "not computed (no income)" if pct["debt_to_income"] is None else round(pct["debt_to_income"]),
    "% of same-age peers whose card balance is lower than yours": round(pct["credit_card"]),
    "% of same-age peers whose total debt is lower than yours": round(pct["total_debt"]),
    "share of peers 60+ days late, %": round(100 * late_share, 1),
    f"{p['state']} card balances 90+ days late, %": round(srow["creditcard_delinq"], 1),
    "US card balances 90+ days late, %": round(urow["creditcard_delinq"], 1),
    "card payoff": "never at this payment" if payoff is None and p["cc"] > 0
    else (f"{payoff[0]} months, ${payoff[1]:,.0f} interest" if payoff else "no balance"),
}
with st.container(border=True):
    st.markdown("#### :material/auto_awesome: Your AI read")
    if st.button("Get the AI read", icon=":material/psychology:", key="ai_btn"):
        with st.spinner("Asking Groq..."):
            st.session_state["ai_personal"] = llm.generate(llm.build_personal_prompt(profile), cache_key=None)
    if "ai_personal" in st.session_state:
        ui.show_ai_text(st.session_state["ai_personal"])
    else:
        st.caption("Sends the numbers above (no name, no state ID beyond the two-letter code) to Groq for a "
                   "plain-English read. Nothing is stored.")
