"""Q3: What drives card delinquency? OLS with Newey-West errors."""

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
    "What drives card delinquency?",
    "Question 3 · Regression",
    "A regression shows what moves with card delinquency: interest rates, unemployment and the payment "
    "burden. It describes the past; it cannot prove what causes delinquency.",
)

with st.container(border=True, key="panel_controls"):
    c1, c2, c3 = st.columns([1.2, 1.6, 1])
    target = c1.radio("Delinquency measure", list(TARGETS), format_func=TARGETS.get)
    predictors = c2.multiselect("Explained by", list(PREDICTORS),
                                default=["TERMCBCCALLNS", "UNRATE", "TDSP"], format_func=PREDICTORS.get)
    lag = c3.slider("Lag (quarters)", 0, 4, 1,
                    help="Use predictor values from this many quarters earlier. A lag of 1 asks: "
                         "does last quarter's rate or unemployment predict this quarter's delinquency?")

# Count the quarters the model can really use: predictors are shifted back by the lag first.
usable = df[[target]].join(df[predictors].shift(lag)).dropna() if predictors else pd.DataFrame()
if not predictors:
    st.warning("Pick at least one predictor to fit the model.", icon=":material/warning:")
    st.stop()
if len(usable) < MIN_ROWS:
    st.warning(f"Only {len(usable)} quarters have all of these series. Need at least {MIN_ROWS}.",
               icon=":material/warning:")
    st.stop()

res = fit_delinquency_model(df, target, predictors, lag=lag)
# Two honesty checks on the fit: do the errors trend, and does the link survive on changes?
changes = fit_changes_model(df, target, predictors, lag=lag)
dw = residual_autocorrelation(res)

k1, k2, k3 = st.columns(3)
ui.kpi(k1, "R squared (levels)", f"{res.r2:.2f}", f"{changes.r2:.2f} on quarter-to-quarter changes",
       help="Share of the variation the model accounts for. The levels figure is inflated when series drift "
            "together over time; the figure on quarterly changes removes that drift.")
ui.kpi(k2, "Quarters used", f"{res.n}", f"{ui.quarter_label(res.start)} to {ui.quarter_label(res.end)}")
ui.kpi(k3, "Significant predictors", f"{(res.pvalues[predictors] < 0.05).sum()} of {len(predictors)}",
       "p-value below 0.05")

with ui.panel("Model output", "Coefficients", "Ordinary least squares, Newey-West standard errors"):
    table = pd.DataFrame({
        "Predictor": [PREDICTORS[p] for p in predictors],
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

if dw < 1:
    ui.callout("Robustness check", f"The R squared of {res.r2:.2f} flatters the model. These series drift "
               f"together for years, and the model's errors trend instead of scattering (Durbin-Watson "
               f"<b>{dw:.2f}</b>; about 2 means no leftover pattern). Refit on quarter-to-quarter changes, the "
               f"same predictors account for <b>{100 * changes.r2:.0f}%</b> of the movement. Read the "
               "coefficients as a description of how these series moved together, not as a forecast.",
               tone="warning")
else:
    ui.callout("Robustness check", f"The model's errors show little leftover pattern (Durbin-Watson "
               f"<b>{dw:.2f}</b>; about 2 is ideal). Refit on quarter-to-quarter changes, the same predictors "
               f"account for <b>{100 * changes.r2:.0f}%</b> of the movement.")

left, right = st.columns([1, 1.4], gap="medium")
with left, ui.panel("Effect size", "Which matters most?"):
    std = standardized_coefs(res, df, predictors, lag=lag).rename(PREDICTORS).sort_values()
    fig = go.Figure(go.Bar(
        x=std.values, y=std.index, orientation="h",
        marker_color=[COLORS["risk"] if v > 0 else COLORS["primary"] for v in std.values],
        text=[f"{v:+.2f}" for v in std.values], textposition="outside",
    ))
    fig.update_layout(height=340, margin={"t": 24, "l": 150, "r": 8}, hovermode="closest",
                      yaxis={"automargin": True},
                      xaxis_range=[min(0, std.min()) * 1.35, max(0, std.max()) * 1.35],
                      xaxis_title="Effect of a 1 SD move (in SDs)")
    st.plotly_chart(fig, width="stretch")
with right, ui.panel("Fit", "Actual vs. model"):
    fig = go.Figure()
    fig.add_scatter(x=res.actual.index, y=res.actual, name="Actual", mode="lines")
    fig.add_scatter(x=res.fitted.index, y=res.fitted, name="Model", mode="lines")
    style_series(fig)
    add_event_shading(fig)
    add_source(fig, "FRED; NY Fed")
    fig.update_layout(height=340, yaxis_title="%")
    st.plotly_chart(fig, width="stretch")

ui.callout("How to read it", "A longer bar means a stronger link with delinquency. Effects are in standard "
                             "deviations, so predictors measured in different units compare fairly. Coral bars "
                             "rise with delinquency, blue bars fall with it. A strong link is not proof of cause.")

with ui.panel("Scatter", "Each predictor against delinquency"):
    fig = make_subplots(rows=1, cols=len(predictors), shared_yaxes=True,
                        subplot_titles=[PREDICTORS[p] for p in predictors])
    shifted = df[predictors].shift(lag).loc[res.actual.index]
    for i, p in enumerate(predictors, start=1):
        fig.add_scatter(x=shifted[p], y=res.actual, mode="markers", row=1, col=i, showlegend=False,
                        marker={"size": 7, "color": COLORS["primary"], "opacity": 0.6}, name=PREDICTORS[p],
                        hovertemplate="%{x:.2f}, %{y:.2f}%<extra></extra>")
    fig.update_layout(height=320, hovermode="closest", margin={"t": 40})
    fig.update_yaxes(title_text="% late", row=1, col=1)
    st.plotly_chart(fig, width="stretch")

st.caption(
    "Correlation, not cause. Quarterly data, ordinary least squares with Newey-West standard errors "
    "(4 lags), which correct for each quarter looking a lot like the one before it."
)

ui.data_status(data.data_as_of())
ui.footer()
