"""Design tokens and the Plotly template every chart uses.

Ported from the Figma Make redesign: blue for data, amber for "now" /
"you", coral only for delinquency and risk. Series are told apart by line style as well as
color, so no chart depends on hue alone.
"""

import plotly.graph_objects as go
import plotly.io as pio

from debtapp.config import EVENTS

COLORS = {
    "primary": "#2864D7",
    "secondary": "#7191DC",
    "accent": "#E9A13B",
    "risk": "#E76543",
    "teal": "#3C9270",
    "slate": "#768296",
    "violet": "#8E69C8",
    "text": "#17243C",
    "muted": "#667287",
    "grid": "#E8EDF3",
    "shade": "rgba(118, 130, 150, 0.12)",
    "background": "#FFFFFF",
}
SERIES_COLORS = [COLORS[c] for c in ("primary", "accent", "teal", "slate", "risk", "violet")]
SERIES_DASHES = ["solid", "dash", "dot", "dashdot", "longdash", "longdashdot"]
TEMPLATE_NAME = "debt"
FONT = "DM Sans, -apple-system, Segoe UI, sans-serif"
HEADING_FONT = "Manrope, DM Sans, sans-serif"


def register_template() -> None:
    """Register the 'debt' Plotly template and make it the default."""
    layout = go.Layout(
        font={"family": FONT, "size": 13, "color": COLORS["muted"]},
        colorway=SERIES_COLORS,
        paper_bgcolor=COLORS["background"],
        plot_bgcolor=COLORS["background"],
        hovermode="x unified",
        hoverlabel={"font": {"family": FONT, "size": 13, "color": "#FFFFFF"},
                    "bgcolor": COLORS["text"], "bordercolor": COLORS["text"]},
        margin={"l": 8, "r": 8, "t": 72, "b": 64},
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0, "title": None,
                "font": {"size": 12}},
        xaxis={"showgrid": False, "linecolor": COLORS["grid"], "ticks": "outside"},
        yaxis={"gridcolor": COLORS["grid"], "zeroline": False},
        title={"font": {"family": HEADING_FONT, "size": 16, "color": COLORS["text"]}, "x": 0, "xanchor": "left"},
    )
    pio.templates[TEMPLATE_NAME] = go.layout.Template(layout=layout)
    pio.templates.default = TEMPLATE_NAME


def add_event_shading(
    fig: go.Figure, events: dict[str, tuple[str, str]] = EVENTS, labels: bool = True
) -> go.Figure:
    """Gray bands for the Great Recession and COVID, labeled unless labels=False."""
    for label, (start, end) in events.items():
        text = {"annotation_text": label, "annotation_position": "top left",
                "annotation_font": {"size": 11, "color": COLORS["muted"]}} if labels else {}
        fig.add_vrect(x0=start, x1=end, fillcolor=COLORS["shade"], line_width=0, layer="below", **text)
    return fig


def style_series(fig: go.Figure) -> go.Figure:
    """Give each line trace its own color and dash pattern, in order."""
    for i, trace in enumerate(t for t in fig.data if t.type == "scatter"):
        trace.line.color = SERIES_COLORS[i % len(SERIES_COLORS)]
        trace.line.dash = SERIES_DASHES[i % len(SERIES_DASHES)]
        trace.line.width = 2.5 if i == 0 else 2
    return fig


def add_source(fig: go.Figure, source: str) -> go.Figure:
    """Small 'Source: ...' note under the plot area."""
    fig.add_annotation(
        text=f"Source: {source}", xref="paper", yref="paper", x=0, y=0, yshift=-44,
        showarrow=False, xanchor="left", yanchor="top", font={"size": 11, "color": COLORS["muted"]},
    )
    return fig
