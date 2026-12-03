"""Q3: What moves with card delinquency? OLS with Newey-West errors.

The page reads top to bottom: how the model works, the settings, the result in
plain words with the fitted formula, which factor matters most, how far to
trust it, and the technical details last.
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from debtapp import data, ui
from debtapp.regression import (fit_changes_model, fit_delinquency_model, residual_autocorrelation,
                                standardized_coefs)
from debtapp.theme import COLORS, add_event_shading, add_source, style_series

TARGETS = {
    "DRCCLACBS": "Bank card loans 30+ days late (FRED)",
    "NYFED_CC": "Card balances 90+ days late (NY Fed)",
}
PREDICTORS = {
    "TERMCBCCALLNS": "Card interest rate",
    "UNRATE": "Unemployment rate",
    "TDSP": "Debt payments / income",
    "CDSP": "Consumer debt payments / income",
    "FEDFUNDS": "Fed funds rate",
}
MIN_ROWS = 20

fred = data.get_fred()
late = data.get_national_delinq()
df = fred.join(late["cc"].rename("NYFED_CC"), how="left")

ui.page_header(
    "What moves with card delinquency?",
    "Question 3 · Regression",
    "A regression lines up card delinquency with the economy over the same years: interest rates, "
    "unemployment and the share of income that goes to debt payments. It describes the past; it cannot "
    "prove what causes delinquency.",
)

with ui.panel("Method", "How the model works"):
    st.markdown(
        "1. **What it explains.** The share of card debt that is late, quarter by quarter. Pick the measure "
        "below: bank card loans 30+ days late (FRED), or card balances 90+ days late (NY Fed).\n"
        "2. **What it explains it with.** Factors that might rise and fall with delinquency, such as the card "
        "interest rate, the unemployment rate and the share of income spent on debt payments.\n"
        "3. **The lag.** Each quarter's delinquency is matched with the factors from earlier quarters. A lag "
        "of 1 asks: do last quarter's conditions line up with this quarter's late payments?\n"
        "4. **The fit.** Ordinary least squares (OLS) finds the one straight-line formula that comes closest "
        "to the real delinquency rate across all quarters: it makes the total of the squared misses as small "
        "as possible. The formula and an example are below."
    )

with st.container(border=True, key="panel_controls"):
    c1, c2, c3 = st.columns([1.2, 1.6, 1])
    target = c1.radio("Delinquency measure", list(TARGETS), format_func=TARGETS.get)
    predictors = c2.multiselect("Explained by", list(PREDICTORS),
                                default=["TERMCBCCALLNS", "UNRATE", "TDSP"], format_func=PREDICTORS.get)
    lag = c3.slider("Lag (quarters)", 0, 4, 1,
                    help="Use the factors' values from this many quarters earlier. 0 means the same quarter.")

# Count the quarters the model can really use: predictors are shifted back by the lag first.
usable = df[[target]].join(df[predictors].shift(lag)).dropna() if predictors else pd.DataFrame()
if not predictors:
    st.warning("Pick at least one factor to fit the model.", icon=":material/warning:")
    st.stop()
if len(usable) < MIN_ROWS:
    st.warning(f"Only {len(usable)} quarters have all of these series. Need at least {MIN_ROWS}.",
               icon=":material/warning:")
    st.stop()

res = fit_delinquency_model(df, target, predictors, lag=lag)
# Two honesty checks on the fit: do the errors trend, and does the link survive on changes?
changes = fit_changes_model(df, target, predictors, lag=lag)
dw = residual_autocorrelation(res)
std = standardized_coefs(res, df, predictors, lag=lag)
top = std.abs().idxmax()
shifted = df[predictors].shift(lag).loc[res.actual.index]
when = {0: "the same quarter", 1: "the quarter before"}.get(lag, f"{lag} quarters before")
span = f"{ui.quarter_label(res.start)} to {ui.quarter_label(res.end)}"


def term(coef: float, label: str) -> str:
    """' + 0.161 × card interest rate', or ' - 0.050 × 4.33' with a value as the label."""
    return f" {'-' if coef < 0 else '+'} {abs(coef):.3f} × {label}"


# The result: one sentence, the formula, and a worked example with real numbers.
with ui.panel("Result", "What the model finds"):
    st.markdown(
        f"Over **{res.n} quarters** ({span}), **{PREDICTORS[top].lower()}** has the strongest link with "
        f"delinquency. The formula follows **{100 * res.r2:.0f}%** of delinquency's ups and downs, and "
        f"**{100 * changes.r2:.0f}%** of its quarter-to-quarter changes (see How far to trust it)."
    )
    const = res.coef.get("const", 0.0)
    # One factor per line so the formula never needs a horizontal scrollbar.
    st.code("delinquency (%) = " + f"{const:.2f}"
            + "".join("\n                 " + term(res.coef[p], PREDICTORS[p].lower()).lstrip()
                      for p in predictors), language=None)
    last = res.actual.index[-1]
    example = f"{const:.2f}" + "".join(term(res.coef[p], f"{shifted.loc[last, p]:.2f}") for p in predictors)
    st.markdown(
        f"**Example, {ui.quarter_label(last)}.** Plug in the factors from {when}: {example} = "
        f"**{res.fitted.loc[last]:.2f}%**. The actual rate was **{res.actual.loc[last]:.2f}%**.\n\n"
        "**Reading the numbers.** The number in front of each factor is its effect: with the other factors "
        "held fixed, 1 point more of that factor goes with that many points more delinquency (less, if the "
        "number is negative)."
    )

with ui.panel("Fit", "Actual vs. model", "The formula's value each quarter next to the real rate. "
              "The gaps are what the chosen factors do not account for."):
    fig = go.Figure()
    fig.add_scatter(x=res.actual.index, y=res.actual, name="Actual", mode="lines")
    fig.add_scatter(x=res.fitted.index, y=res.fitted, name="Model", mode="lines")
    style_series(fig)
    add_event_shading(fig)
    add_source(fig, "FRED; NY Fed")
    fig.update_layout(height=340, yaxis_title="% late")
    st.plotly_chart(fig, width="stretch")

with ui.panel("Effect size", "Which factor matters most?",
              "Each factor's effect for a typical move (one standard deviation), so factors measured in "
              "different units compare fairly."):
    ordered = std.rename(PREDICTORS).sort_values()
    fig = go.Figure(go.Bar(
        x=ordered.values, y=ordered.index, orientation="h",
        marker_color=[COLORS["risk"] if v > 0 else COLORS["primary"] for v in ordered.values],
        text=[f"{v:+.2f}" for v in ordered.values], textposition="outside",
    ))
    fig.update_layout(height=80 + 55 * len(ordered), margin={"t": 24, "l": 150, "r": 8},
                      hovermode="closest", yaxis={"automargin": True},
                      xaxis_range=[min(0, ordered.min()) * 1.35, max(0, ordered.max()) * 1.35],
                      xaxis_title="Effect of a typical move (in standard deviations)")
    st.plotly_chart(fig, width="stretch")
    ui.callout("How to read it", "A longer bar means a stronger link. Coral bars rise with delinquency, blue "
                                 "bars fall with it. A value of 0.5 means a typical move in that factor goes "
                                 "with half a typical move in delinquency.")

ui.section("Robustness", "How far to trust it", "Two checks on whether the fit is as good as it looks.")
k1, k2, k3 = st.columns(3)
ui.kpi(k1, "R squared (levels)", f"{res.r2:.2f}", "share of ups and downs followed",
       help="1 would mean the formula matches every quarter exactly. Inflated when the series drift together "
            "over many years.")
ui.kpi(k2, "R squared on changes", f"{changes.r2:.2f}", "same factors, quarterly changes",
       help="Refits the model on how much each series changed from one quarter to the next. This removes "
            "the long shared drift.")
ui.kpi(k3, "Durbin-Watson", f"{dw:.2f}", "about 2: misses are random",
       help="Checks whether the model's misses come in long streaks. Well below 2 means they do.")

held = [PREDICTORS[p].lower() for p in predictors if changes.pvalues[p] < 0.05]
dropped = [PREDICTORS[p].lower() for p in predictors if changes.pvalues[p] >= 0.05]
if not held:
    on_changes = "On changes, no factor shows a clear link."
else:
    on_changes = (f"On changes, {', '.join(held)} still {'shows' if len(held) == 1 else 'show'} a clear link"
                  + (f"; {', '.join(dropped)} no longer {'does' if len(dropped) == 1 else 'do'}" if dropped
                     else "") + ".")
if dw < 1:
    ui.callout("Robustness check", f"The R squared of {res.r2:.2f} flatters the model. These series drift "
               f"together for years, so the model misses in long streaks (Durbin-Watson <b>{dw:.2f}</b>). "
               f"Refit on quarter-to-quarter changes, which removes that drift, the same factors follow "
               f"<b>{100 * changes.r2:.0f}%</b> of the movement. {on_changes} Read the formula as a "
               "description of how these series moved together, not as a forecast.", tone="warning")
else:
    ui.callout("Robustness check", f"The model's misses show little pattern (Durbin-Watson <b>{dw:.2f}</b>; "
               f"about 2 is ideal). Refit on quarter-to-quarter changes, the same factors follow "
               f"<b>{100 * changes.r2:.0f}%</b> of the movement. {on_changes}")

with st.expander(":material/functions: Model details: coefficients, p-values and scatter plots"):
    st.markdown(f"**Coefficients** ({(res.pvalues[predictors] < 0.05).sum()} of {len(predictors)} factors "
                "have a p-value below 0.05)")
    table = pd.DataFrame({
        "Factor": [PREDICTORS[p] for p in predictors],
        "Coefficient": res.coef[predictors].values,
        "95% CI low": res.conf_int.loc[predictors, "lower"].values,
        "95% CI high": res.conf_int.loc[predictors, "upper"].values,
        "p-value": res.pvalues[predictors].values,
    })
    table["Reading"] = [
        f"+1 point in {PREDICTORS[p].lower()} goes with {c:+.2f} points of delinquency"
        + (" (not significant)" if pv >= 0.05 else "")
        for p, c, pv in zip(predictors, table["Coefficient"], table["p-value"])
    ]
    st.dataframe(table.round(3), hide_index=True, width="stretch")
    st.caption("95% CI: the range the true effect most likely falls in. A p-value below 0.05 means a link "
               "this strong would be unlikely if there were no link at all.")

    st.markdown("**Each factor against delinquency**")
    fig = make_subplots(rows=1, cols=len(predictors), shared_yaxes=True,
                        subplot_titles=[PREDICTORS[p] for p in predictors])
    for i, p in enumerate(predictors, start=1):
        fig.add_scatter(x=shifted[p], y=res.actual, mode="markers", row=1, col=i, showlegend=False,
                        marker={"size": 7, "color": COLORS["primary"], "opacity": 0.6}, name=PREDICTORS[p],
                        hovertemplate="%{x:.2f}, %{y:.2f}%<extra></extra>")
    fig.update_layout(height=320, hovermode="closest", margin={"t": 40})
    fig.update_yaxes(title_text="% late", row=1, col=1)
    st.plotly_chart(fig, width="stretch")

st.caption(
    "Correlation, not cause. Quarterly data, ordinary least squares with Newey-West standard errors "
    "(4 lags), which widen the uncertainty ranges because each quarter looks a lot like the one before it."
)

ui.footer()
