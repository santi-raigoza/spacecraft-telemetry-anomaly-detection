"""Plotly figure builders, one per panel. Each draws only data up to the cursor."""
import numpy as np
import plotly.graph_objects as go

from tad.replay import (WARN_FRAC, alerts_until, clip_segments, labelled_sequences, status_at,
                        view_window)

# Theme colours, matching assets/style.css
TEXT = "#e9ebee"
MUTED = "#8b919a"
GRID = "#2a2e35"
OK = "#3ecfb2"
AMBER = "rgba(232, 179, 57, {a})"
RED = "rgba(229, 72, 77, {a})"
FONT = "Barlow, system-ui, sans-serif"
VIOLET = "rgba(169, 139, 255, {a})"  # injected anomalies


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


def telemetry_figure(data, cursor, show_labels=True, show_injected=True):
    """Signal over the scrolling window, labelled and injected anomalies, model alert bands and
    alert starts."""
    signal = data["signal"]
    lo, hi = view_window(cursor)
    y0, y1 = y_limits(signal)
    fig = go.Figure(layout=base_layout(
        xaxis_range=[lo - 0.5, hi + 0.5], yaxis_range=[y0, y1]))

    bands = [(labelled_sequences(data), AMBER)] * show_labels + [(data["injected"], VIOLET)] * show_injected
    for segments, colour in bands:
        for s, e in clip_segments(segments, lo, cursor):
            fig.add_shape(type="rect", x0=s - 0.5, x1=e + 0.5, yref="paper", y0=0, y1=1,
                          layer="below", line=dict(width=1, color=colour.format(a=0.5)),
                          fillcolor=colour.format(a=0.16))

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


STATUS_COLOURS = {"none": "#4a5058", "green": OK, "amber": AMBER.format(a=1), "red": RED.format(a=1)}


def score_limits(score, threshold):
    """Log-axis range covering the whole channel's scores and the threshold zone, padded."""
    lo = min(float(np.nanmin(score)), WARN_FRAC * threshold)
    hi = max(float(np.nanmax(score)), threshold)
    return np.log10(lo) - 0.15, np.log10(hi) + 0.15


def score_figure(data, cursor):
    """Anomaly score over the scrolling window on a log axis, with the threshold zones."""
    score, thr = data["score"], data["threshold"]
    lo, hi = view_window(cursor)
    ly0, ly1 = score_limits(score, thr)
    y0, y1 = 10 ** ly0, 10 ** ly1
    x0, x1 = lo - 0.5, hi + 0.5
    fig = go.Figure(layout=base_layout(
        xaxis_range=[x0, x1], yaxis=dict(base_layout()["yaxis"], type="log", range=[ly0, ly1], dtick=1),
        margin=dict(l=40, r=8, t=8, b=32)))

    # Amber warning band from WARN_FRAC·thr, red hatched alert zone above the threshold.
    fig.add_shape(type="rect", xref="paper", x0=0, x1=1, y0=WARN_FRAC * thr, y1=thr,
                  layer="below", line_width=0, fillcolor=AMBER.format(a=0.18))
    fig.add_trace(go.Scatter(
        x=[x0, x1, x1, x0, x0], y=[thr, thr, y1, y1, thr], mode="lines", fill="toself",
        hoverinfo="skip", line_width=0, fillcolor=RED.format(a=0.04),
        fillpattern=dict(shape="/", fgcolor=RED.format(a=0.3), bgcolor="rgba(0,0,0,0)",
                         size=7, solidity=0.12)))

    # Alert runs as faint red columns, lined up with the telemetry panel's bands.
    runs = alerts_until(data["alerts"], score, cursor)
    xs, ys = band_polygons(clip_segments([(r["start"], r["end"]) for r in runs], lo, cursor), y0, y1)
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", fill="toself", hoverinfo="skip",
                             line=dict(width=1, color=RED.format(a=0.45)),
                             fillcolor=RED.format(a=0.1)))

    fig.add_shape(type="line", xref="paper", x0=0, x1=1, y0=thr, y1=thr,
                  line=dict(color=RED.format(a=0.9), width=1.2, dash="dot"))
    fig.add_annotation(xref="paper", x=0, y=np.log10(thr), text=f"threshold {thr:.2f}",
                       showarrow=False, xanchor="left", yanchor="bottom",
                       font=dict(size=11, color=RED.format(a=0.9)))

    x = np.arange(lo, cursor + 1)
    fig.add_trace(go.Scatter(
        x=x, y=score[lo:cursor + 1], mode="lines", line=dict(color=OK, width=1.4),
        hovertemplate="Step %{x}<br>Score %{y:.3f}<extra></extra>"))

    status = status_at(score, thr, cursor)
    if status != "none":
        fig.add_trace(go.Scatter(
            x=[cursor], y=[score[cursor]], mode="markers", hoverinfo="skip",
            marker=dict(size=8, color=STATUS_COLOURS[status], line=dict(width=1.5, color="#111317"))))
    return fig


def gauge_figure(data, cursor):
    """Current score on a gauge running to 2·threshold; the number shows the true score."""
    score, thr = data["score"], data["threshold"]
    status = status_at(score, thr, cursor)
    value = None if status == "none" else float(score[cursor])
    colour = STATUS_COLOURS[status]
    top = 2 * thr
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=value,
        number=dict(valueformat=".2f", font=dict(size=24, color=colour)),
        gauge=dict(
            shape="angular",
            axis=dict(range=[0, top], tickvals=[0, thr, top], ticktext=["0", f"{thr:.1f}", f"{top:.0f}+"],
                      tickfont=dict(color=MUTED, size=10), tickcolor=GRID, ticklen=4),
            bar=dict(color=colour, thickness=0.3),
            bgcolor="rgba(0,0,0,0)", borderwidth=0,
            steps=[dict(range=[0, WARN_FRAC * thr], color="rgba(62, 207, 178, 0.10)"),
                   dict(range=[WARN_FRAC * thr, thr], color=AMBER.format(a=0.25)),
                   dict(range=[thr, top], color=RED.format(a=0.18))],
            threshold=dict(line=dict(color=RED.format(a=1), width=2), thickness=0.9, value=thr)),
    ))
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font=dict(family=FONT, color=TEXT),
                      margin=dict(l=26, r=26, t=22, b=0))
    return fig


def preview_figure(base, injected, lo, hi, segment):
    """Steps lo..hi before (muted) and after (violet) a draft injection over `segment`."""
    x = np.arange(lo, hi + 1)
    both = np.r_[base[lo:hi + 1], injected[lo:hi + 1]]
    y0, y1 = y_limits(both)
    fig = go.Figure(layout=base_layout(
        xaxis_range=[lo - 0.5, hi + 0.5], yaxis_range=[y0, y1], margin=dict(l=36, r=8, t=6, b=26),
        yaxis=dict(base_layout()["yaxis"], nticks=4), xaxis=dict(base_layout()["xaxis"], nticks=5)))
    if segment:
        s, e = segment
        fig.add_shape(type="rect", x0=s - 0.5, x1=e + 0.5, yref="paper", y0=0, y1=1, layer="below",
                      line=dict(width=1, color=VIOLET.format(a=0.5)), fillcolor=VIOLET.format(a=0.12))
    fig.add_trace(go.Scatter(x=x, y=base[lo:hi + 1], mode="lines", line=dict(color=MUTED, width=1.2),
                             hovertemplate="Step %{x}<br>Original %{y:.3f}<extra></extra>"))
    if segment:  # injected values only where they differ, joined to the original at each end
        a, b = max(lo, segment[0] - 1), min(hi, segment[1] + 1)
        fig.add_trace(go.Scatter(x=np.arange(a, b + 1), y=injected[a:b + 1], mode="lines",
                                 line=dict(color=VIOLET.format(a=1), width=1.6),
                                 hovertemplate="Step %{x}<br>Injected %{y:.3f}<extra></extra>"))
    return fig
