"""Q4: Which states are stretched? K-Means on state debt profiles."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from debtapp import data, llm, ui
from debtapp.clustering import CLUSTER_FEATURES, cluster_states, k_diagnostics, state_features
from debtapp.theme import COLORS

LABELS = {
    "auto": "Auto $/person", "creditcard": "Card $/person", "mortgage": "Mortgage $/person",
    "studentloan": "Student $/person", "auto_delinq": "Auto % late", "creditcard_delinq": "Card % late",
    "mortgage_delinq": "Mortgage % late", "studentloan_delinq": "Student % late",
}
# Cluster 0 always has the highest card delinquency, so it gets the risk color.
CLUSTER_COLORS = [COLORS[c] for c in ("risk", "accent", "primary", "teal", "slate", "violet", "secondary", "muted")]

panel = data.get_state_panel()
us = data.get_state_us_total()

ui.page_header(
    "Which states are stretched?",
    "Question 4 · State profiles",
    "K-Means groups states by how much their residents owe and how much of it is 90+ days late.",
)

years = sorted(panel.index.get_level_values("year").unique())
c1, c2 = st.columns([1, 2])
year = c1.selectbox("Year", years[::-1], index=0)
k = c2.slider("Number of groups (k)", 2, 8, 4,
              help="K-Means needs k chosen up front. The chart below helps pick it.")

X = state_features(panel, year)
if X.attrs["dropped"]:
    st.caption(f"Left out for missing data in {year}: {', '.join(X.attrs['dropped'])}.")

labels, profiles = cluster_states(X, k)
members = labels.groupby(labels).apply(lambda s: ", ".join(sorted(s.index)))
prompt_table = profiles.assign(example_states=members.map(lambda m: ", ".join(m.split(", ")[:6])))
named = llm.generate(llm.build_cluster_prompt(prompt_table), cache_key=f"q4_{year}_k{k}", prefer_cache=True)
names = llm.parse_cluster_names(named.text, k)
group = labels.map(lambda c: f"{c}. {names[c]}")
order = [f"{c}. {names[c]}" for c in range(k)]

st.subheader("Profile of each group")
table = profiles.rename(columns=LABELS)
table.insert(0, "Group", [names[c] for c in profiles.index])
table["States"] = members
st.dataframe(
    table, hide_index=True, width="stretch",
    column_config={c: st.column_config.NumberColumn(format="$%,.0f") for c in table if "$" in c}
    | {c: st.column_config.NumberColumn(format="%.1f%%") for c in table if "% late" in c},
)
st.caption("Groups are ordered by card delinquency, highest first. "
           + ("Names written by Groq from the averages above." if named.source != "unavailable"
              else "Groq unavailable, so groups are numbered."))

st.subheader(f"The map, {year}")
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

left, right = st.columns(2)
with left:
    st.subheader("Look up a state")
    state = st.selectbox("State", sorted(X.index), index=sorted(X.index).index("FL"))
    row, us_row = X.loc[state], us.loc[year, CLUSTER_FEATURES]
    st.markdown(f"**{state}** is in group **{group[state]}**.")
    compare = pd.DataFrame({state: row, "US": us_row}).rename(index=LABELS)
    compare["vs. US"] = (100 * (compare[state] / compare["US"] - 1)).map("{:+.0f}%".format)
    st.dataframe(compare.round(1), width="stretch")
with right:
    st.subheader("Highest card delinquency")
    top = X["creditcard_delinq"].sort_values(ascending=False).head(10)[::-1]
    fig = go.Figure(go.Bar(x=top.values, y=top.index, orientation="h", text=[f"{v:.1f}%" for v in top],
                           textposition="outside",
                           marker_color=[CLUSTER_COLORS[labels[s]] for s in top.index]))
    fig.add_vline(x=us.loc[year, "creditcard_delinq"], line_dash="dash", line_color=COLORS["slate"],
                  annotation_text="US", annotation_position="top")
    fig.update_layout(height=380, hovermode="closest", xaxis_title="% of card balances 90+ days late")
    st.plotly_chart(fig, width="stretch")

with st.expander(":material/tune: How many groups? Elbow and silhouette"):
    diag = k_diagnostics(X)
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Elbow: within-group spread", "Silhouette: separation"])
    fig.add_scatter(x=diag["k"], y=diag["inertia"], mode="lines+markers", row=1, col=1, showlegend=False,
                    line={"color": COLORS["primary"]})
    fig.add_scatter(x=diag["k"], y=diag["silhouette"], mode="lines+markers", row=1, col=2, showlegend=False,
                    line={"color": COLORS["accent"]})
    fig.add_vline(x=k, line_dash="dot", line_color=COLORS["slate"])
    fig.update_layout(height=320, hovermode="closest", margin={"t": 40})
    st.plotly_chart(fig, width="stretch")
    best = int(diag.loc[diag["silhouette"].idxmax(), "k"])
    st.caption(f"Silhouette runs from -1 to 1; higher means cleaner groups. It peaks at k={best} "
               f"({diag['silhouette'].max():.2f}). Scores this low mean states blend into each other, "
               "so treat the groups as tendencies, not hard categories. Features are standardized first.")

with st.container(border=True):
    st.markdown("#### :material/auto_awesome: What the groups mean")
    ui.show_ai_text(named)
