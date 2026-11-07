import plotly.graph_objects as go
import plotly.io as pio

from debtapp.theme import (
    SERIES_DASHES,
    TEMPLATE_NAME,
    add_event_shading,
    add_source,
    register_template,
    style_series,
)


def test_register_template_sets_default():
    register_template()
    assert pio.templates.default == TEMPLATE_NAME
    assert pio.templates[TEMPLATE_NAME].layout.hovermode == "x unified"


def test_event_shading_adds_two_bands():
    fig = add_event_shading(go.Figure())
    assert len(fig.layout.shapes) == 2


def test_style_series_uses_distinct_dashes():
    fig = go.Figure([go.Scatter(y=[1, 2]), go.Scatter(y=[2, 3]), go.Scatter(y=[3, 4])])
    style_series(fig)
    assert [t.line.dash for t in fig.data] == SERIES_DASHES[:3]


def test_add_source_annotation():
    fig = add_source(go.Figure(), "FRED")
    assert fig.layout.annotations[0].text == "Source: FRED"
