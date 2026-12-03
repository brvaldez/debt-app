"""Where do you stand? Your debts, a payoff plan, and how you compare.

One press of the button computes both plans in Python (debtapp.plan) and asks
Groq to write it up from those numbers (debtapp.advice). The app does not
save what is typed here.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from debtapp import data, ui
from debtapp.advice import fmt_money, fmt_months, plan_facts, write_plan
from debtapp.config import AGECL_LABELS
from debtapp.plan import MAX_MONTHS, Debt, check_inputs, clean_name, compare, first_win, interest_only_gap
from debtapp.scf import age_to_agecl, peer_percentiles, weighted_share
from debtapp.theme import COLORS

DEBT_KINDS = ["Credit card", "Student loan", "Auto loan", "Mortgage", "Personal loan", "Medical", "Other"]

fred = data.get_fred()
scf = data.get_scf()
panel = data.get_state_panel()
us = data.get_state_us_total()

latest = panel.index.get_level_values("year").max()
states = panel.xs(latest, level="year").dropna(subset=["creditcard", "creditcard_delinq"])
card_rate = round(float(fred["TERMCBCCALLNS"].dropna().iloc[-1]), 1)

EXAMPLE = pd.DataFrame([
    {"Name": "Store card", "Type": "Credit card", "Balance ($)": 1_500, "Rate (APR %)": 29.9, "Minimum ($/month)": 45},
    {"Name": "Visa", "Type": "Credit card", "Balance ($)": 4_000, "Rate (APR %)": card_rate, "Minimum ($/month)": 120},
    {"Name": "Car", "Type": "Auto loan", "Balance ($)": 15_000, "Rate (APR %)": 7.5, "Minimum ($/month)": 320},
    {"Name": "Student loan", "Type": "Student loan", "Balance ($)": 25_000, "Rate (APR %)": 5.5,
     "Minimum ($/month)": 280},
    # Small, interest-free: snowball pays it first, avalanche last, so the two plans differ.
    {"Name": "Medical bill", "Type": "Medical", "Balance ($)": 600, "Rate (APR %)": 0.0, "Minimum ($/month)": 25},
])
BUTTON = "Compare my payoff plans"
CHEAP, QUICK = "Cheapest", "Quickest first win"


def short_months(m: int | None) -> str:
    """'5 yr 1 mo' so the value fits a third of a card."""
    if m is None:
        return "never"
    years, months = divmod(m, 12)
    return " ".join(p for p in (f"{years} yr" if years else "", f"{months} mo" if months or not years else "") if p)

STRATEGY = {"avalanche": "Avalanche: highest rate first", "snowball": "Snowball: smallest balance first"}

ui.page_header(
    "Where do you stand?",
    "Your turn",
    "List your debts and what you can pay each month. You get a payoff plan, a comparison with households "
    "in your age group (2025 Survey of Consumer Finances), and your state's card delinquency next to the US.",
)

with st.form("profile"):
    st.markdown("**About you** (the defaults are a made-up example)")
    a, b, c = st.columns(3)
    age = a.number_input("Age", 18, 95, 30, key="age")
    income = b.number_input("Annual household income ($)", 0, 5_000_000, 60_000, step=1_000, key="income")
    state = c.selectbox("State", sorted(states.index), index=sorted(states.index).index("FL"), key="state")

    st.markdown("**Your debts.** One row each; add or delete rows as needed. Every debt needs its minimum "
                "monthly payment (on your statement).")
    table = st.data_editor(
        EXAMPLE, key="debts", num_rows="dynamic", hide_index=True, width="stretch",
        column_config={
            "Name": st.column_config.TextColumn(help="Any label, e.g. 'Chase card'."),
            "Type": st.column_config.SelectboxColumn(options=DEBT_KINDS, required=True),
            "Balance ($)": st.column_config.NumberColumn(min_value=0, step=100, format="$%d"),
            "Rate (APR %)": st.column_config.NumberColumn(min_value=0.0, max_value=60.0, step=0.1,
                                                          format="%.1f%%"),
            "Minimum ($/month)": st.column_config.NumberColumn(min_value=0, step=5, format="$%d"),
        },
    )
    budget = st.number_input("How much can you put toward all your debts each month? ($)", 0, 1_000_000, 900,
                             step=25, key="budget",
                             help="Everything you can pay per month, minimums included.")
    submitted = st.form_submit_button(BUTTON, icon=":material/compare_arrows:", key="submit", type="primary")


def to_debts(df: pd.DataFrame) -> tuple[list[Debt], list[str]]:
    """Rows with a balance become Debts; names are cleaned, blank ones get the type, repeats a number.

    Also returns the names whose rate was left blank: the plan treats those as 0%, and the page says so.
    """
    debts, no_rate, seen = [], [], {}
    for _, row in df.fillna({"Name": "", "Minimum ($/month)": 0}).iterrows():
        balance = float(row.get("Balance ($)") or 0)
        if balance <= 0:
            continue
        kind = str(row.get("Type") or "Other")
        name = clean_name(row["Name"], kind)
        seen[name] = seen.get(name, 0) + 1
        if seen[name] > 1:
            name = f"{name} ({seen[name]})"
        if pd.isna(row["Rate (APR %)"]):
            no_rate.append(name)
        debts.append(Debt(name, kind, balance, float(row["Rate (APR %)"] if pd.notna(row["Rate (APR %)"]) else 0),
                          float(row["Minimum ($/month)"])))
    return debts, no_rate


if submitted:
    st.session_state.pop("my_plan", None)
    debts, no_rate = to_debts(table)
    problems = check_inputs(debts, budget)
    if problems:
        for p in problems:
            st.error(p, icon=":material/error:")
        st.stop()

    total = sum(d.balance for d in debts)
    cc = sum(d.balance for d in debts if d.kind == "Credit card")
    group = age_to_agecl(age)
    age_label = AGECL_LABELS[group].lower()
    pct = peer_percentiles(scf, age, income, cc, total)
    srow, urow = states.loc[state], us.loc[latest]
    situation = {"age group": age_label, "annual household income": f"${income:,.0f}"}
    if pct["debt_to_income"] is not None:
        situation["debt-to-income (total debt / income)"] = f"{total / income:.2f}x"
        situation["% of same-age peers with lower debt-to-income"] = f"{pct['debt_to_income']:.0f}%"
    situation |= {
        "% of same-age peers with a lower credit card balance": f"{pct['credit_card']:.0f}%",
        "% of same-age peers with lower total debt": f"{pct['total_debt']:.0f}%",
        "share of same-age peers 60+ days late on a payment last year (SCF 2025)":
            f"{100 * weighted_share(scf, 'LATE60', scf['AGECL'] == group):.1f}%",
        f"{state} card balances 90+ days late ({latest})": f"{srow['creditcard_delinq']:.1f}%",
        f"US card balances 90+ days late ({latest})": f"{urow['creditcard_delinq']:.1f}%",
    }
    comp = compare(debts, budget)
    with st.spinner("Building your plan..."):
        # Debt names go along so a digit inside a name ("Card 9000") is not read as a number.
        result = write_plan(plan_facts(comp, budget, situation), names=[d.name for d in debts])
    notes = [f"**{n}**: no rate entered, so the plan treats it as 0% interest. Add the APR for a real answer."
             for n in no_rate]
    notes += [f"**{d.name}**: the ${d.minimum:,.0f} minimum is ${interest_only_gap(d):,.0f} short of one month's "
              f"interest, so on minimums alone this debt grows." for d in debts if interest_only_gap(d) > 0]
    state_note = (f"In {state}, {srow['creditcard_delinq']:.1f}% of card balances were 90+ days late in "
                  f"Q4 {latest}, compared with {urow['creditcard_delinq']:.1f}% for the US.")
    st.session_state["my_plan"] = {"comp": comp, "result": result, "group": group, "age_label": age_label,
                                   "state_note": state_note,
                                   "dti": None if income <= 0 else total / income, "notes": notes}

if "my_plan" not in st.session_state:
    st.caption(f"Press **{BUTTON}** to see your plans.")
    st.stop()

mine = st.session_state["my_plan"]
comp, result = mine["comp"], mine["result"]
for note in mine["notes"]:
    st.warning(note, icon=":material/warning:")

# The two plans side by side, straight from Python.
# "Quickest first win" is whichever method clears one debt soonest (snowball on a tie).
cheap = comp.plan
quick = min((comp.snowball, comp.avalanche), key=lambda r: first_win(r) or MAX_MONTHS)
ui.section("Your result", "Two ways to pay it off",
           "Same monthly budget. Cheapest pays the least interest. Quickest first win clears one debt soonest, "
           "which can cost more interest and take longer overall.")
cols = st.columns(2, gap="medium")
for col, kicker, key, res in [(cols[0], CHEAP, "cheapest", cheap), (cols[1], QUICK, "first_win", quick)]:
    with col, ui.panel(kicker, STRATEGY[res.strategy], key=key):
        a, b, c = st.columns(3)
        a.metric("Debt-free in", short_months(res.months), help=fmt_months(res.months))
        b.metric("Total interest", fmt_money(res.total_interest) if res.months else "never paid off")
        c.metric("First debt gone", short_months(first_win(res)), help=fmt_months(first_win(res)))
        # Listed in the order the extra money goes, which is the order to act on.
        st.markdown("\n".join(f"{i}. **{n}**, gone after {fmt_months(res.payoff_month[n])}"
                              for i, n in enumerate(res.target_order or list(res.payoff_month), start=1)))
        st.caption("Extra money goes to the first debt on the list that still has a balance. A debt lower down "
                   "can still finish earlier on its minimum payment alone.")
        if comp.same_plan or cheap is quick:
            st.caption("With your debts the cheapest plan also gives the quickest first win.")
        elif kicker == CHEAP and quick.months and cheap.months \
                and quick.total_interest - cheap.total_interest >= 1:
            ui.callout("Why pick it", f"Saves <b>{fmt_money(quick.total_interest - cheap.total_interest)}</b> "
                                      "in interest compared with quickest first win.")
        elif kicker == QUICK and first_win(quick) and first_win(cheap) \
                and first_win(cheap) > first_win(quick):
            ui.callout("Why pick it", f"Your first debt is gone <b>{fmt_months(first_win(cheap) - first_win(quick))}"
                                      "</b> sooner, which can keep you going.")

# The panel: the written plan, by Groq or by the template.
with st.container(border=True, key="panel_plan"):
    st.markdown("#### :material/route: Your payoff plan")
    if comp.plan.months is None:
        st.warning("At this budget your debts are never paid off. Raise the monthly amount.",
                   icon=":material/warning:")
    # Plan sections are '###' headings; shrink them so they sit under the panel title.
    st.markdown(result.text.replace("### ", "##### "))
    st.caption(
        "Written by Groq (openai/gpt-oss-120b) from numbers computed in Python. The app rejects any draft "
        "that contains a number it did not compute; it cannot check the wording around the numbers, so "
        "the cards above are the reference." if result.source == "live" else
        "Built-in template: Groq was unavailable or its draft used a number the app did not compute."
    )
st.caption("Minimum payments are held fixed. Real card minimums shrink as the balance falls, so paying only "
           "the minimums usually takes even longer than shown.")

# Supporting visuals only, no repeated numbers.
left, right = st.columns(2, gap="medium")
with left, ui.panel("Your plan", "Your balances under each plan"):
    view = st.segmented_control("Plan", [CHEAP, QUICK], default=CHEAP, key="plan_view",
                                label_visibility="collapsed") or CHEAP
    bal = (cheap if view == CHEAP else quick).balances
    fig = go.Figure()
    for name in bal.columns:
        fig.add_scatter(x=bal.index, y=bal[name], name=name, stackgroup="one", mode="lines", line_width=0.5)
    fig.update_layout(height=340, hovermode="x unified",
                      xaxis_title="Months from now", yaxis_title="$ owed")
    st.plotly_chart(fig, width="stretch")
with right, ui.panel("Peers", "Debt-to-income vs. people your age", key="peers"):
    if mine["dti"] is None:
        st.warning("Enter an income above $0 to compare debt-to-income with your peers.",
                   icon=":material/warning:")
    else:
        peers = scf[scf["AGECL"] == mine["group"]]
        ratios = peers["DEBT2INC"].to_numpy()
        cap = float(np.quantile(ratios, 0.99))
        you = mine["dti"]
        counts, edges = np.histogram(np.clip(ratios, 0, cap), bins=40, weights=peers["WGT"])
        fig = go.Figure(go.Bar(x=(edges[:-1] + edges[1:]) / 2, y=100 * counts / counts.sum(),
                               marker_color=COLORS["primary"], opacity=0.75, name="Peers",
                               hovertemplate="debt/income %{x:.2f}: %{y:.1f}% of peers<extra></extra>"))
        fig.add_vline(x=min(you, cap), line_color=COLORS["accent"], line_width=3,
                      annotation_text="You" + (" (off the chart)" if you > cap else ""),
                      annotation_position="top right", annotation_font_color=COLORS["accent"])
        fig.update_layout(title=f"Households aged {mine['age_label']}", height=340,
                          hovermode="closest", bargap=0.05, xaxis_title="Total debt / annual income (top 1% clipped)",
                          yaxis_title="% of households")
        st.plotly_chart(fig, width="stretch")
    st.caption(f"Peers are the {AGECL_LABELS[mine['group']].lower()} households in the 2025 Survey of Consumer "
               "Finances (4,360 households across all ages, weighted to the US). The survey has no state "
               "field, so the state comparison below uses NY Fed data instead. The survey's card figure is the "
               "balance left after the last payment: if you pay your card in full each month, compare with "
               "$0, not your statement balance.")
    st.caption(mine["state_note"] + " Source: NY Fed.")

ui.footer()
