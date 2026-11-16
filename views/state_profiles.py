"""Q4: Which states are stretched? K-Means on state debt profiles."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from debtapp import data, llm, ui
from debtapp.clustering import CLUSTER_FEATURES, cluster_history, cluster_states, k_diagnostics, state_features
from debtapp.theme import COLORS

LABELS = {
    "auto": "Auto $/person", "creditcard": "Card $/person", "mortgage": "Mortgage $/person",
    "studentloan": "Student $/person", "auto_delinq": "Auto % late", "creditcard_delinq": "Card % late",
    "mortgage_delinq": "Mortgage % late", "studentloan_delinq": "Student % late",
}
# Cluster 0 always has the highest card delinquency, so it gets the risk color.
# Eight clearly different hues: k goes up to 8 and no two groups may look alike on the map.
CLUSTER_COLORS = [COLORS[c] for c in ("risk", "accent", "primary", "teal", "violet", "slate")] + ["#46B5D8", "#8A5A3C"]
# Missed federal student loan payments went unreported in these Q4 snapshots: the payment pause
# (2020 to 2023), then the grace period that ran to September 2024.
PAUSE_YEARS = range(2020, 2025)

panel = data.get_state_panel()
us = data.get_state_us_total()


@st.cache_data
def history(k: int) -> pd.DataFrame:
    return cluster_history(panel, k)


ui.page_header(
    "Which states are stretched?",
    "Question 4 · State profiles",
    "K-Means groups states by how much their residents owe and how much of it is 90+ days late.",
)

years = sorted(panel.index.get_level_values("year").unique())
c1, c2 = st.columns([1, 2])
year = c1.selectbox(
    "Data year (NY Fed state snapshot)", years[::-1], index=0,
    help="Which year of NY Fed state data the groups are built from. Each year has, for every state, "
         "debt per person and the % of balances 90+ days late for cards, auto, mortgages and student "
         f"loans. Each year is a Q4 snapshot. Pick 2009 to see the financial crisis, {years[-1]} for the "
         "latest.",
)
k = c2.slider("Number of groups (k)", 2, 8, 4,
              help="K-Means needs k chosen up front. The chart below helps pick it.")

X = state_features(panel, year)
st.caption(f"{len(X)} places are grouped in {year}: states and DC"
           + (", plus Puerto Rico (PR)." if "PR" in X.index else ".")
           + (f" Left out for missing data: {', '.join(X.attrs['dropped'])}." if X.attrs["dropped"] else "")
           + (f" In {year} missed federal student loan payments were not reported to credit bureaus (the payment "
              "pause, then a one-year grace period after payments resumed in late 2023), so the student loan "
              f"late share ({us.loc[year, 'studentloan_delinq']:.1f}% nationally) says little about borrowers "
              "that year." if year in PAUSE_YEARS else ""))

labels, profiles = cluster_states(X, k)
members = labels.groupby(labels).apply(lambda s: ", ".join(sorted(s.index)))
prompt_table = profiles.assign(example_states=members.map(lambda m: ", ".join(m.split(", ")[:6])))
# Names are written ahead of time by scripts/name_clusters.py; the page never calls Groq.
named = llm.load_cached(f"q4_{year}_k{k}")
names = llm.parse_cluster_names(named.text if named else "", k)
group = labels.map(lambda c: f"{c}. {names[c]}")
order = [f"{c}. {names[c]}" for c in range(k)]

with ui.panel("Groups", "Profile of each group", "Average of each measure across the states in a group"):
    table = profiles.rename(columns=LABELS)
    table.insert(0, "Group", [names[c] for c in profiles.index])
    table["States"] = members
    st.dataframe(
        table, hide_index=True, width="stretch",
        column_config={c: st.column_config.NumberColumn(format="$%,.0f") for c in table if "$" in c}
        | {c: st.column_config.NumberColumn(format="%.1f%%") for c in table if "% late" in c},
    )
    st.caption("Groups are ordered by card delinquency, highest first. Dollar figures are per person with a "
               "credit report (NY Fed), which is higher than per resident. "
               + ("K-Means made the groups; the names are short labels written ahead of time by Groq "
                  "(openai/gpt-oss-120b) from these averages." if named
                  else "No saved names for this year and k, so groups are numbered."))

with ui.panel("Geography", f"The map, {year}", f"States grouped into {k} profiles by K-Means"):
    map_df = X.assign(group=group, state=X.index)
    fig = px.choropleth(
        map_df, locations="state", locationmode="USA-states", scope="usa",
        color="group", category_orders={"group": order},
        color_discrete_sequence=CLUSTER_COLORS,
        hover_name="state", hover_data={c: ":.1f" for c in ("creditcard", "creditcard_delinq", "mortgage")}
        | {"state": False, "group": True},
        labels=LABELS | {"group": "Group"},
    )
    fig.update_traces(marker_line_color="#FFFFFF", marker_line_width=1)
    fig.update_layout(height=520, hovermode="closest", legend={"y": 1.0, "title": None},
                      margin={"l": 0, "r": 0, "t": 40, "b": 0},
                      geo={"bgcolor": "rgba(0,0,0,0)", "lakecolor": "#FFFFFF"})
    # No scroll zoom: scrolling the page past the map must not shrink it mid-demo.
    st.plotly_chart(fig, width="stretch", config={"scrollZoom": False})
ui.callout("How to read it", "K-Means looks at eight measures at once: debt per person and the share "
                             "90+ days late for cards, auto, mortgages and student loans. A state can land in a "
                             "high-risk group even when one of its numbers looks average.")

left, right = st.columns(2, gap="medium")
with left, ui.panel("State lookup", "Compare a state with the US"):
    state = st.selectbox("State", sorted(X.index), index=sorted(X.index).index("FL"))
    row, us_row = X.loc[state], us.loc[year, CLUSTER_FEATURES]
    st.markdown(f"**{state}** is in group **{group[state]}**.")
    past = history(k).loc[state].dropna()
    top = int((past == 0).sum())
    st.markdown(f"From {past.index.min()} to {past.index.max()}, {state} was in the highest-delinquency "
                f"group in **{top} of {len(past)} years** (with {k} groups).")
    compare = pd.DataFrame({state: row, "US": us_row}).rename(index=LABELS)
    compare["vs. US"] = (100 * (compare[state] / compare["US"] - 1)).map("{:+.0f}%".format)
    st.dataframe(compare.round(1), width="stretch")
with right, ui.panel("Risk ranking", "Highest card delinquency", f"Top 10 states, {year}"):
    top = X["creditcard_delinq"].sort_values(ascending=False).head(10)[::-1]
    fig = go.Figure(go.Bar(x=top.values, y=top.index, orientation="h", text=[f"{v:.1f}%" for v in top],
                           textposition="outside",
                           marker_color=[CLUSTER_COLORS[labels[s]] for s in top.index]))
    fig.add_vline(x=us.loc[year, "creditcard_delinq"], line_dash="dash", line_color=COLORS["slate"],
                  annotation_text="US", annotation_position="top")
    fig.update_layout(height=380, hovermode="closest", xaxis_title="% of card balances 90+ days late",
                      xaxis_range=[0, top.max() * 1.15])  # room for the value labels
    st.plotly_chart(fig, width="stretch")

with st.expander(":material/tune: How many groups? Elbow and silhouette"):
    diag = k_diagnostics(X)
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Elbow: within-group spread", "Silhouette: separation"])
    fig.add_scatter(x=diag["k"], y=diag["inertia"], mode="lines+markers", row=1, col=1, showlegend=False,
                    line={"color": COLORS["primary"]})
    fig.add_scatter(x=diag["k"], y=diag["silhouette"], mode="lines+markers", row=1, col=2, showlegend=False,
                    line={"color": COLORS["accent"]})
    best = int(diag.loc[diag["silhouette"].idxmax(), "k"])
    fig.add_vline(x=k, line_dash="dot", line_color=COLORS["slate"],
                  annotation_text=f"k used: {k}", annotation_position="top right")
    fig.add_scatter(x=[best], y=[diag["silhouette"].max()], mode="markers+text", row=1, col=2,
                    showlegend=False, text=[f"highest: k={best}"], textposition="bottom center",
                    marker={"size": 13, "symbol": "circle-open", "color": COLORS["risk"], "line": {"width": 2}})
    fig.update_layout(height=320, hovermode="closest", margin={"t": 40})
    st.plotly_chart(fig, width="stretch")
    lo, hi = diag["silhouette"].min(), diag["silhouette"].max()
    sizes = profiles["n_states"].astype(int).tolist()
    alone = [s for c in profiles.index[profiles["n_states"] == 1] for s in labels.index[labels == c]]
    st.caption(
        f"The dotted line is the k you picked, not a result. Silhouette runs from -1 to 1 (higher means "
        f"cleaner groups); in {year} every k scores between {lo:.2f} and {hi:.2f}, so no k is clearly best "
        f"and states blend into each other. k={best} scores highest in {year}. With k={k} the groups hold "
        f"{', '.join(map(str, sizes))} places"
        + (f"; {' and '.join(alone)} sit{'s' if len(alone) == 1 else ''} alone, which marks an outlier rather "
           "than a pattern" if alone else "")
        + ". The default of 4 is a judgment call for readable groups, not a statistical optimum. "
        "Features are standardized first."
    )

ui.data_status(data.data_as_of())
ui.footer()
