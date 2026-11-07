"""Q3: What drives card delinquency? OLS with Newey-West errors."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from debtapp import data, ui
from debtapp.llm import build_trend_prompt
from debtapp.regression import fit_delinquency_model, standardized_coefs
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

fred, status = data.get_fred()
late = data.get_national_delinq()
df = fred.join(late["cc"].rename("NYFED_CC"), how="left")

ui.page_header(
    "What drives card delinquency?",
    "Question 3 · Regression",
    "A linear regression of card delinquency on interest rates, unemployment and the payment burden.",
)

with st.container(border=True):
    c1, c2, c3 = st.columns([1.2, 1.6, 1])
    target = c1.radio("Delinquency measure", list(TARGETS), format_func=TARGETS.get)
    predictors = c2.multiselect("Explained by", list(PREDICTORS),
                                default=["TERMCBCCALLNS", "UNRATE", "TDSP"], format_func=PREDICTORS.get)
    lag = c3.slider("Lag (quarters)", 0, 4, 1,
                    help="Use predictor values from this many quarters earlier. A lag of 1 asks: "
                         "does last quarter's rate or unemployment predict this quarter's delinquency?")

usable = df[[target, *predictors]].dropna() if predictors else pd.DataFrame()
if not predictors:
    st.warning("Pick at least one predictor to fit the model.", icon=":material/warning:")
    st.stop()
if len(usable) < MIN_ROWS:
    st.warning(f"Only {len(usable)} quarters have all of these series. Need at least {MIN_ROWS}.",
               icon=":material/warning:")
    st.stop()

res = fit_delinquency_model(df, target, predictors, lag=lag)

k1, k2, k3 = st.columns(3)
ui.kpi(k1, "R squared", f"{res.r2:.2f}", f"explains {100 * res.r2:.0f}% of the ups and downs")
ui.kpi(k2, "Quarters used", f"{res.n}", f"{ui.quarter_label(res.start)} to {ui.quarter_label(res.end)}")
ui.kpi(k3, "Significant predictors", f"{(res.pvalues[predictors] < 0.05).sum()} of {len(predictors)}",
       "p-value below 0.05")

st.subheader("Coefficients")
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

left, right = st.columns([1, 1.4])
with left:
    std = standardized_coefs(res, df, predictors).rename(PREDICTORS).sort_values()
    fig = go.Figure(go.Bar(
        x=std.values, y=std.index, orientation="h",
        marker_color=[COLORS["risk"] if v > 0 else COLORS["primary"] for v in std.values],
        text=[f"{v:+.2f}" for v in std.values], textposition="outside",
    ))
    fig.update_layout(title="Which matters most?", height=360, hovermode="closest",
                      xaxis_title="Effect of a 1 SD move, in SDs of delinquency")
    st.plotly_chart(fig, width="stretch")
with right:
    fig = go.Figure()
    fig.add_scatter(x=res.actual.index, y=res.actual, name="Actual", mode="lines")
    fig.add_scatter(x=res.fitted.index, y=res.fitted, name="Model", mode="lines")
    style_series(fig)
    add_event_shading(fig)
    add_source(fig, "FRED; NY Fed")
    fig.update_layout(title="Actual vs. model", height=360, yaxis_title="%")
    st.plotly_chart(fig, width="stretch")

st.subheader("Each predictor against delinquency")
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

ui.ai_box(
    build_trend_prompt({
        "model": f"OLS of {TARGETS[target]} on {', '.join(PREDICTORS[p] for p in predictors)}, lag {lag}",
        "R squared": round(res.r2, 3),
        "quarters": f"{res.n} ({ui.quarter_label(res.start)} to {ui.quarter_label(res.end)})",
        **{f"coefficient on {PREDICTORS[p]}": f"{res.coef[p]:+.3f} (p={res.pvalues[p]:.3f})"
           for p in predictors},
        "caveat": "correlation, not causation",
    }, ask="Explain in plain English what the model says drives delinquency."),
    cache_key=f"q3_{target}_{lag}_{'-'.join(predictors)}",
)
ui.data_status(status)
