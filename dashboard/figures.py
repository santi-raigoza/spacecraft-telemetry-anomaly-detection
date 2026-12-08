"""Plotly figure builders, one per panel. Each draws only data up to the cursor."""
import numpy as np
import plotly.graph_objects as go

from tad.replay import alerts_until, clip_segments, view_window

# Theme colours, matching assets/style.css
TEXT = "#e9ebee"
MUTED = "#8b919a"
GRID = "#2a2e35"
OK = "#3ecfb2"
AMBER = "rgba(232, 179, 57, {a})"
RED = "rgba(229, 72, 77, {a})"
FONT = "Barlow, system-ui, sans-serif"


def base_layout(**kw):
    """Transparent dark layout with fixed axes: no zoom, so the view always tracks the cursor."""
    axis = dict(gridcolor=GRID, zeroline=False, linecolor=GRID, tickcolor=GRID,
                tickfont=dict(color=MUTED, size=11), fixedrange=True)
    layout = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                  font=dict(family=FONT, color=TEXT), margin=dict(l=44, r=12, t=8, b=32),
                  showlegend=False, hovermode="closest",
                  hoverlabel=dict(bgcolor="#1f2329", bordercolor=GRID, font=dict(family=FONT)),
                  xaxis=dict(axis, tickformat="d"), yaxis=dict(axis))
    layout.update(kw)
    return layout


def y_limits(signal, pad=0.08):
    """The whole channel's range, padded, so the axis never rescales during a replay."""
    lo, hi = float(np.nanmin(signal)), float(np.nanmax(signal))
    span = (hi - lo) or 1.0
    return lo - pad * span, hi + pad * span


def band_polygons(segments, y0, y1):
    """One scatter path of closed rectangles over inclusive step segments, None-separated."""
    xs, ys = [], []
    for s, e in segments:
        a, b = s - 0.5, e + 0.5
        xs += [a, b, b, a, a, None]
        ys += [y0, y0, y1, y1, y0, None]
    return xs, ys


def telemetry_figure(data, cursor, show_labels=True):
    """Signal over the scrolling window, labelled anomalies, model alert bands and alert starts."""
    signal = data["signal"]
    lo, hi = view_window(cursor)
    y0, y1 = y_limits(signal)
    fig = go.Figure(layout=base_layout(
        xaxis_range=[lo - 0.5, hi + 0.5], yaxis_range=[y0, y1]))

    if show_labels:
        for s, e in clip_segments(data["sequences"], lo, cursor):
            fig.add_shape(type="rect", x0=s - 0.5, x1=e + 0.5, yref="paper", y0=0, y1=1,
                          layer="below", line=dict(width=1, color=AMBER.format(a=0.5)),
                          fillcolor=AMBER.format(a=0.16))

    runs = alerts_until(data["alerts"], data["score"], cursor)
    xs, ys = band_polygons(clip_segments([(r["start"], r["end"]) for r in runs], lo, cursor), y0, y1)
    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode="lines", fill="toself", hoverinfo="skip",
        line=dict(width=1, color=RED.format(a=0.7)), fillcolor=RED.format(a=0.06),
        fillpattern=dict(shape="/", fgcolor=RED.format(a=0.45), bgcolor="rgba(0,0,0,0)",
                         size=7, solidity=0.15)))

    x = np.arange(lo, cursor + 1)
    fig.add_trace(go.Scatter(
        x=x, y=signal[lo:cursor + 1], mode="lines", line=dict(color=OK, width=1.6),
        hovertemplate="Step %{x}<br>Value %{y:.3f}<extra></extra>"))

    starts = [r for r in runs if r["start"] >= lo]
    fig.add_trace(go.Scatter(
        x=[r["start"] for r in starts], y=[signal[r["start"]] for r in starts],
        mode="markers", marker=dict(symbol="diamond", size=10, color=RED.format(a=1),
                                    line=dict(width=1.5, color="#111317")),
        customdata=[[r["end"], "ongoing" if r["ongoing"] else "", r["peak"]] for r in starts],
        hovertemplate="Alert from step %{x}<br>to %{customdata[0]} %{customdata[1]}"
                      "<br>Peak score %{customdata[2]:.3f}<extra></extra>"))
    return fig
