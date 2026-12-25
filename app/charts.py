"""One visual language for all charts: thin marks, light grid, text in ink rather than series colours."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

INK, MUTED, GRID = "#1c2430", "#5d6876", "#e6eaef"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9aa5b1"
RISK_ORDER = ["Out of stock", "High", "Medium", "Low"]
RISK_COLOURS = {
    "Out of stock": "#8f1d1d",
    "High": "#d64545",
    "Medium": "#e0a100",
    "Low": "#b8c2cc",
    "Too few deliveries": "#dfe4ea",
}


def figure(height: int = 340, x_title: str = "", y_title: str = "", legend: bool = False) -> go.Figure:
    chart = go.Figure()
    chart.update_layout(
        height=height,
        margin=dict(l=8, r=16, t=28 if legend else 8, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=INK, size=13),
        showlegend=legend,
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title=None),
        hoverlabel=dict(bgcolor="white", font_color=INK, bordercolor=GRID),
        bargap=0.3,
        xaxis=dict(
            title=x_title, showgrid=False, linecolor=GRID, tickfont_color=MUTED, title_font_color=MUTED, automargin=True
        ),
        yaxis=dict(
            title=y_title,
            gridcolor=GRID,
            zeroline=False,
            tickfont_color=MUTED,
            title_font_color=MUTED,
            automargin=True,
            separatethousands=True,
        ),
    )
    return chart


def show(chart: go.Figure, key: str) -> None:
    st.plotly_chart(chart, width="stretch", key=key, theme=None, config={"displayModeBar": False})


def line(
    chart: go.Figure, x, y, name: str, colour: str = BLUE, dash: str | None = None, hover: str = "%{y:,.0f}"
) -> None:
    chart.add_scatter(
        x=x,
        y=y,
        name=name,
        mode="lines",
        line=dict(color=colour, width=2, dash=dash),
        hovertemplate=hover + f"<extra>{name}</extra>",
    )
    chart.update_layout(hovermode="x unified")


def band(chart: go.Figure, x, low, high, name: str) -> None:
    chart.add_scatter(x=x, y=high, mode="lines", line_width=0, showlegend=False, hoverinfo="skip")
    chart.add_scatter(
        x=x,
        y=low,
        mode="lines",
        line_width=0,
        fill="tonexty",
        fillcolor="rgba(244,114,48,0.18)",
        name=name,
        hoverinfo="skip",
    )


def bars(
    labels: pd.Series,
    values: pd.Series,
    x_title: str,
    colour: str = BLUE,
    text: str = "%{x:,.0f}",
    height: int | None = None,
) -> go.Figure:
    """Horizontal bars, largest at the top."""
    chart = figure(height or max(180, 30 * len(labels) + 60), x_title=x_title)
    chart.add_bar(
        x=values,
        y=labels,
        orientation="h",
        marker=dict(color=colour, cornerradius=3),
        texttemplate=text,
        textposition="outside",
        cliponaxis=False,
        hovertemplate="%{y}: " + text + "<extra></extra>",
        textfont_color=INK,
    )
    chart.update_yaxes(autorange="reversed", showgrid=False, tickfont_color=INK)
    chart.update_xaxes(showgrid=True, gridcolor=GRID)
    chart.update_layout(margin_r=60)
    return chart
