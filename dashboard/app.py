"""Mission-control replay dashboard. Run: uv run python dashboard/app.py"""
import json
from functools import lru_cache

import numpy as np
from dash import ALL, Dash, Input, Output, State, callback, ctx, dcc, html, no_update
from dash.exceptions import PreventUpdate

from tad.data import load_labels
from fetch_models import MODELS
from figures import gauge_figure, preview_figure, score_figure, telemetry_figure
from tad.inject import KINDS, apply_injections, injection_segments
from tad.metrics import alert_segments
from tad.replay import (WARN_FRAC, advance, alert_log, channel_catalog, channel_groups,
                        channel_status, injection_results, labelled_sequences, overall_status,
                        prepare_channel, running_metrics, with_injections)

LABELS = load_labels()
CATALOG = channel_catalog(LABELS)
LIVE = CATALOG[CATALOG.model_path.notna()]
LOADED = {chan: prepare_channel(chan, LABELS, path) for chan, path in LIVE.model_path.items()}
CHANNEL = LIVE.index[0]
MISSION = LIVE.loc[CHANNEL, "spacecraft"]
N = len(LOADED[CHANNEL]["signal"])

SPEEDS = [1, 5, 20, 50]  # steps per tick
TICK_MS = 200
START = {"cursor": 0, "playing": False, "speed": SPEEDS[0]}

FONTS = "https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&display=swap"

app = Dash(__name__, title="Telemetry anomaly replay", external_stylesheets=[FONTS])


@lru_cache(maxsize=64)
def _current(chan, key):
    return with_injections(LOADED[chan], json.loads(key))


def current(chan, injections):
    """A channel's replay data with its injections applied; `injections` is {chan: [...]}."""
    return _current(chan, json.dumps((injections or {}).get(chan, []), sort_keys=True))


def live_data(injections):
    """Every live channel's current data."""
    return {chan: current(chan, injections) for chan in LOADED}


def at(d, cursor):
    """The cursor clamped to a channel's length."""
    return min(cursor, len(d["score"]) - 1)


def panel(title, body, cls="", note=None):
    """A titled card; `note` sits right of the title."""
    head = [html.H2(title, className="panel-title")]
    if note is not None:
        head.append(html.Div(note, className="panel-note"))
    return html.Section([html.Header(head, className="panel-head"), body],
                        className=f"panel {cls}".strip())


def empty(text, id=None):
    return html.Div(text, id=id, className="empty") if id else html.Div(text, className="empty")


header = html.Header(className="topbar", children=[
    html.Div(className="brand", children=[
        html.Span(className="brand-mark"),
        html.Span("TAD", className="brand-name"),
    ]),
    html.Div(className="topbar-context", children=[
        html.Div([html.Span("Mission", className="label"),
                  html.Span(MISSION, id="header-mission", className="value")]),
        html.Div([html.Span("Channel", className="label"),
                  html.Span(CHANNEL, id="header-channel", className="value")]),
    ]),
    html.Div(className="topbar-status", children=[
        html.Button(id="inject-open", className="inject-open", n_clicks=0,
                    title="Inject a synthetic anomaly", children=[
                        html.I(className="inject-mark"), html.Span("Inject"),
                        html.Span("0", id="inject-count", className="inject-count")]),
        html.Div(id="header-status", className="status-pill status-none",
                 children=[html.Span(className="dot"), html.Span("Waiting for data")]),
        html.Div(className="bell", title="Unacknowledged alerts", children=[
            html.Span("Alerts", className="label"),
            html.Span("0", id="header-alerts", className="bell-count"),
        ]),
    ]),
])

STATUS_WORDS = {"none": "No score", "green": "Normal", "amber": "Warning", "red": "Anomaly"}
HEADER_WORDS = {**STATUS_WORDS, "none": "Waiting for data"}


def viewer_src(spacecraft):
    """The 3D viewer page for a spacecraft; the page shows a note if it has no model."""
    model = MODELS.get(spacecraft)
    query = f"?model=models/{model['file']}" if model else ""
    return app.get_asset_url("viewer.html") + query


def credit(spacecraft):
    model = MODELS.get(spacecraft)
    if not model:
        return ""
    return ["3D model: ", html.A(model["credit"], href=model["page"], target="_blank",
                                 rel="noopener")]


craft = html.Section(className="craft", children=[
    html.Div(id="craft-view", className="craft-stage status-none", children=[
        html.Iframe(id="craft-frame", src=viewer_src(MISSION), className="craft-frame",
                    title="Spacecraft 3D model"),
        html.Div(id="craft-badge", className="craft-badge status-none", children=[
            html.Span(className="dot"),
            html.Span(CHANNEL, id="craft-channel", className="craft-badge-chan"),
            html.Span(STATUS_WORDS["none"], id="craft-status", className="craft-badge-status"),
        ]),
    ]),
    html.Div(className="craft-caption", children=[
        html.Span(MISSION, id="craft-name", className="craft-name"),
        html.Span(credit(MISSION), id="craft-credit", className="craft-credit"),
    ]),
])

GRAPH_CONFIG = {"displayModeBar": False, "responsive": True}

telemetry = panel(
    "Telemetry",
    dcc.Graph(id="telemetry-graph", className="graph", config=GRAPH_CONFIG,
              figure=telemetry_figure(LOADED[CHANNEL], START["cursor"])),
    cls="telemetry",
    note=html.Div(className="legend", children=[
        html.Span([html.I(className="swatch line"), "Signal"]),
        html.Button([html.I(className="swatch label-band"), "Labelled anomaly"],
                    id="toggle-labels", className="legend-toggle on", n_clicks=0,
                    title="Hide labelled anomalies"),
        html.Button([html.I(className="swatch inject-band"), "Injected"],
                    id="toggle-injected", className="legend-toggle on", n_clicks=0,
                    title="Hide injected anomalies"),
        html.Span([html.I(className="swatch alert-band"), "Model alert"]),
    ]),
)

def chan_tile(chan, live):
    """A live channel is a button with a status light; the rest are greyed, not clickable."""
    if not live:
        return html.Span(chan, className="chan-tile off", title=f"{chan}: no model")
    return html.Button([html.Span(className="dot"), html.Span(chan)], n_clicks=0,
                       id={"type": "chan", "chan": chan}, title=f"{chan}: select",
                       className="chan-tile status-none")


def chan_group(craft, live, off):
    return html.Div(className="chan-group", children=[
        html.Div([html.Span(craft, className="chan-group-name"),
                  html.Span(f"{len(live)} of {len(live) + len(off)} live", className="label")],
                 className="chan-group-head"),
        html.Div([chan_tile(c, True) for c in live], className="chan-tiles"),
        html.Div("No model", className="chan-subhead label"),
        html.Div([chan_tile(c, False) for c in off], className="chan-tiles"),
    ])


status_grid = panel("Channels", html.Div(
    [chan_group(*g) for g in channel_groups(CATALOG)] + [dcc.Store(id="selected", data=CHANNEL)],
    id="status-grid", className="status-grid",
), cls="channels", note=f"{len(LIVE)} of {len(CATALOG)} live")

score = panel("Anomaly score", html.Div(className="score-body", children=[
    dcc.Graph(id="score-graph", className="graph", config=GRAPH_CONFIG,
              figure=score_figure(LOADED[CHANNEL], START["cursor"])),
    dcc.Graph(id="score-gauge", className="gauge", config=GRAPH_CONFIG,
              figure=gauge_figure(LOADED[CHANNEL], START["cursor"])),
]), cls="score", note=html.Div(className="legend", children=[
    html.Span([html.I(className="swatch warn-band"), f"≥ {WARN_FRAC:.0%} of threshold"]),
    html.Span([html.I(className="swatch alert-band"), "Alert"]),
]))

alerts_panel = panel("Alert log", html.Div(className="alert-log", children=[
    html.Div(className="alert-row alert-head", children=[
        html.Span("Channel"), html.Span("Start"), html.Span("End"), html.Span("Peak"), html.Span()]),
    html.Div(id="alert-rows", className="alert-rows", children=empty("No alerts yet")),
    dcc.Store(id="acked", data=[]),
]), cls="alerts", note=html.Button("Acknowledge all", id="ack-all", n_clicks=0,
                                   className="ack-all", disabled=True))

def clock_text(cursor):
    return f"T+ {cursor:05d}"


def track_bands(segments):
    """Event bands on the scrub track, placed where the slider puts those steps."""
    bands = []
    for s, e in segments:
        left, width = 100 * s / (N - 1), 100 * (e - s) / (N - 1)
        bands.append(html.Span(className="track-band", title=f"{s}–{e}",
                               style={"left": f"{left:.3f}%", "width": f"{width:.3f}%"}))
    return bands


def lanes(d):
    """(label, injected, alert) bands for a channel's scrub track."""
    return (track_bands(sorted(labelled_sequences(d))), track_bands(sorted(d["injected"])),
            track_bands(alert_segments(d["alerts"])))


START_LANES = lanes(LOADED[CHANNEL])


playback = html.Div(id="playback", className="playback", children=[
    html.Button(id="play", className="play-btn", title="Play", n_clicks=0),
    html.Div(className="speeds", role="group", title="Playback speed", children=[
        html.Button(f"{x}×", id={"type": "speed", "value": x}, n_clicks=0,
                    className="speed-btn active" if x == START["speed"] else "speed-btn")
        for x in SPEEDS
    ]),
    html.Div(className="scrub", children=[
        html.Div(className="track", children=[
            html.Div(START_LANES[0], id="label-lane", className="track-lane label-lane"),
            html.Div(START_LANES[1], id="inject-lane", className="track-lane inject-lane"),
            html.Div(START_LANES[2], id="alert-lane", className="track-lane alert-lane"),
        ]),
        dcc.Slider(id="scrub", min=0, max=N - 1, step=1, value=START["cursor"], marks=None,
                   updatemode="drag", allow_direct_input=False, className="scrub-slider"),
    ]),
    dcc.Store(id="playback-state", data=START),
    dcc.Store(id="injections", data={}),  # {chan: [injection, ...]}
    dcc.Interval(id="tick", interval=TICK_MS, disabled=True),
])

KIND_NAMES = {"spike": "Spike", "flatline": "Flatline", "drift": "Drift",
              "level_shift": "Level shift", "noise": "Noise"}
KIND_HELP = {"spike": "A short jump in value.",
             "flatline": "The sensor sticks at its current value.",
             "drift": "A slow ramp away from normal.",
             "level_shift": "A sudden constant offset.",
             "noise": "Extra random jitter."}
DEFAULT_KIND = "spike"
DEFAULT_LEAD = 100
PREVIEW = 400  # steps shown ahead of the cursor


def draft_injection(kind, cursor, lead, duration, magnitude, existing, n):
    """(injection, None) for the form's values, or (None, reason) if they can't be injected."""
    if lead is None or lead < 1 or int(lead) != lead:
        return None, "Start must be a whole number of steps, at least 1."
    if duration is None or duration < 1 or int(duration) != duration:
        return None, "Duration must be a whole number of steps, at least 1."
    uses_magnitude = KINDS[kind]["magnitude"] is not None
    if uses_magnitude and (magnitude is None or magnitude <= 0):
        return None, "Magnitude must be above 0."
    start = cursor + int(lead)
    if start > n - 1:
        return None, "That start is past the end of the data."
    next_id = max((j["id"] for j in existing), default=0) + 1
    return {"id": next_id, "kind": kind, "start": start, "duration": int(duration),
            "magnitude": float(magnitude) if uses_magnitude else None, "seed": next_id}, None


def draft_view(chan, injections, cursor, kind, lead, duration, magnitude):
    """(preview figure, start note, error, apply disabled) for the form's draft injection."""
    d = current(chan, injections)
    n = len(d["signal"])
    cursor = at(d, cursor)
    existing = (injections or {}).get(chan, [])
    draft, error = draft_injection(kind, cursor, lead, duration, magnitude, existing, n)
    if draft:
        injected = apply_injections(LOADED[chan]["signal"], existing + [draft])
        [segment] = injection_segments([draft], n)
        note = f"at T+ {draft['start']:05d}"
    else:
        injected, segment, note = d["signal"], None, ""
    hi = min(n - 1, max(cursor + PREVIEW - 1, segment[1] + 20 if segment else 0))
    return preview_figure(d["signal"], injected, cursor, hi, segment), note, error or "", draft is None


START_DRAFT = draft_view(CHANNEL, {}, START["cursor"], DEFAULT_KIND, DEFAULT_LEAD,
                         KINDS[DEFAULT_KIND]["duration"], KINDS[DEFAULT_KIND]["magnitude"])


def field(label, input_id, value, unit, **kw):
    return html.Label(id=f"{input_id}-row", className="field", children=[
        html.Span(label, className="field-label"),
        dcc.Input(id=input_id, type="number", value=value, debounce=False, className="field-input",
                  **kw),
        html.Span(unit, className="field-unit"),
    ])


drawer = html.Aside(id="inject-drawer", className="drawer", role="dialog",
                    **{"aria-label": "Inject anomaly"}, children=[
    html.Header(className="drawer-head", children=[
        html.Div([html.H2("Inject anomaly", className="panel-title"),
                  html.Span(["into ", html.B(CHANNEL, id="inject-chan")], className="label")]),
        html.Button("✕", id="inject-close", n_clicks=0, className="drawer-close",
                    title="Close (Esc)", **{"aria-label": "Close"}),
    ]),
    html.Div(className="drawer-body", children=[
        html.Div(className="drawer-section", children=[
            html.Span("Type", className="field-label"),
            html.Div(className="kinds", role="group", children=[
                html.Button(KIND_NAMES[k], id={"type": "kind", "kind": k}, n_clicks=0,
                            className="kind-btn active" if k == DEFAULT_KIND else "kind-btn")
                for k in KINDS]),
            html.P(KIND_HELP[DEFAULT_KIND], id="inject-kind-help", className="kind-help"),
        ]),
        html.Div(className="drawer-section fields", children=[
            field("Starts in", "inject-lead", DEFAULT_LEAD, "steps", min=1, step=1),
            html.Div(START_DRAFT[1], id="inject-start", className="field-note"),
            field("Duration", "inject-duration", KINDS[DEFAULT_KIND]["duration"], "steps",
                  min=1, step=1),
            field("Magnitude", "inject-magnitude", KINDS[DEFAULT_KIND]["magnitude"], "σ",
                  min=0, step=0.5),
        ]),
        html.Div(className="drawer-section", children=[
            html.Div(className="preview-head", children=[
                html.Span("Preview", className="field-label"),
                html.Div(className="legend", children=[
                    html.Span([html.I(className="swatch original"), "Original"]),
                    html.Span([html.I(className="swatch injected"), "Injected"]),
                ]),
            ]),
            dcc.Graph(id="inject-preview", className="preview", config=GRAPH_CONFIG,
                      figure=START_DRAFT[0], style={"height": "180px"}),
        ]),
        html.Div(className="drawer-section", children=[
            html.Div(className="preview-head", children=[
                html.Span(["Active on ", html.Span(CHANNEL, id="inject-list-chan")],
                          className="field-label"),
                html.Button("Clear all", id="inject-clear", n_clicks=0, className="ack-all",
                            disabled=True),
            ]),
            html.Div(empty("Nothing injected yet"), id="inject-list", className="inject-list"),
        ]),
    ]),
    html.Footer(className="drawer-foot", children=[
        html.Div(START_DRAFT[2], id="inject-error", className="inject-error", role="status"),
        html.Button("Inject", id="inject-apply", n_clicks=0, className="inject-apply",
                    disabled=START_DRAFT[3]),
    ]),
    dcc.Store(id="inject-kind", data=DEFAULT_KIND),
    dcc.Store(id="drawer-open", data=False),
])


def pct(x):
    return "—" if np.isnan(x) else f"{x:.0%}"


def kpi_values(m):
    """Footer text for running_metrics output: three ratios, the event counts, latency."""
    latency = m["mean_latency"]
    return [pct(m["precision"]), pct(m["recall"]), pct(m["f05"]),
            str(m["tp"]), str(m["fp"]), str(m["fn"]),
            "—" if np.isnan(latency) else f"{latency:.0f}"]


def selected_metrics(chan, cursor, injections=None):
    d = current(chan, injections)
    return running_metrics(d["alerts"], d["sequences"], d["classes"], d["y"], at(d, cursor))


KPI_IDS = ["kpi-precision", "kpi-recall", "kpi-f05", "kpi-tp", "kpi-fp", "kpi-fn", "kpi-latency"]
START_KPIS = kpi_values(selected_metrics(CHANNEL, START["cursor"]))


def kpi(name, i, title):
    return html.Div(className="kpi", title=title, children=[
        html.Span(START_KPIS[i], id=KPI_IDS[i], className="kpi-value"),
        html.Span(name, className="label"),
    ])


COUNTS = ["tp", "fp", "fn"]


def count_classes(values):
    """Counts take their colour only once nonzero."""
    return [f"kpi-count {k}" + (" hit" if v != "0" else "") for k, v in zip(COUNTS, values[3:6])]


def count(name, i, cls, title):
    return html.Div(id=f"kpi-count-{cls}", className=count_classes(START_KPIS)[i - 3], title=title,
                    children=[
        html.Span(name, className="label"),
        html.Span(START_KPIS[i], id=KPI_IDS[i], className="kpi-count-value"),
    ])


footer = html.Footer(className="footbar", children=[
    html.Div(id="kpis", className="kpis", children=[
        kpi("Precision", 0, "Alert runs that hit a labelled event, so far"),
        kpi("Recall", 1, "Labelled events started so far that were detected"),
        kpi("F0.5", 2, "Event F-score weighting precision twice as much as recall"),
        html.Div(className="kpi-side", children=[
            html.Div(className="kpi-counts", children=[
                count("TP", 3, "tp", "Detected events"),
                count("FP", 4, "fp", "Alert runs touching no labelled event"),
                count("FN", 5, "fn", "Labelled events not (yet) detected"),
            ]),
            html.Div(className="kpi-latency", title="Mean steps from event start to first alert",
                     children=[html.Span("Mean latency", className="label"),
                               html.Span(START_KPIS[6], id=KPI_IDS[6], className="kpi-count-value"),
                               html.Span("steps", className="label")]),
        ]),
    ]),
    playback,
    html.Div(className="clock", children=[
        html.Span("Mission step", className="label"),
        html.Span(clock_text(START["cursor"]), id="clock", className="clock-value"),
        html.Span(f"of {N - 1:05d}", className="label"),
    ]),
])

app.layout = html.Div(className="shell", children=[
    header,
    html.Main(className="grid", children=[craft, telemetry, status_grid, score, alerts_panel]),
    footer,
    drawer,
])

@callback(
    Output("playback-state", "data"),
    Output("scrub", "value"),
    Output("clock", "children"),
    Output("play", "className"),
    Output("play", "title"),
    Output("tick", "disabled"),
    Output({"type": "speed", "value": ALL}, "className"),
    Input("tick", "n_intervals"),
    Input("play", "n_clicks"),
    Input({"type": "speed", "value": ALL}, "n_clicks"),
    Input("scrub", "value"),
    State("playback-state", "data"),
)
def playback_engine(_tick, _play, _speeds, scrub, state):
    """The one owner of the cursor: every panel reads playback-state, never the slider."""
    trigger = ctx.triggered_id
    if trigger == "tick":
        state = advance(state, "tick", N)
    elif trigger == "play":
        state = advance(state, "toggle", N)
    elif trigger == "scrub":
        state = advance(state, "seek", N, value=scrub)
    elif isinstance(trigger, dict):
        state = advance(state, "speed", N, value=trigger["value"])
    playing = state["playing"]
    return (state, state["cursor"], clock_text(state["cursor"]),
            "play-btn playing" if playing else "play-btn", "Pause" if playing else "Play",
            not playing,
            ["speed-btn active" if x == state["speed"] else "speed-btn" for x in SPEEDS])


@callback(
    Output("telemetry-graph", "figure"),
    Output("toggle-labels", "className"),
    Output("toggle-labels", "title"),
    Output("toggle-injected", "className"),
    Output("toggle-injected", "title"),
    Input("playback-state", "data"),
    Input("toggle-labels", "n_clicks"),
    Input("toggle-injected", "n_clicks"),
    Input("selected", "data"),
    Input("injections", "data"),
)
def update_telemetry(state, label_clicks, inject_clicks, chan, injections):
    show, show_inj = label_clicks % 2 == 0, inject_clicks % 2 == 0
    d = current(chan, injections)
    return (telemetry_figure(d, at(d, state["cursor"]), show_labels=show, show_injected=show_inj),
            "legend-toggle on" if show else "legend-toggle",
            "Hide labelled anomalies" if show else "Show labelled anomalies",
            "legend-toggle on" if show_inj else "legend-toggle",
            "Hide injected anomalies" if show_inj else "Show injected anomalies")


@callback(
    Output("score-graph", "figure"),
    Output("score-gauge", "figure"),
    Input("playback-state", "data"),
    Input("selected", "data"),
    Input("injections", "data"),
)
def update_score(state, chan, injections):
    d = current(chan, injections)
    i = at(d, state["cursor"])
    return score_figure(d, i), gauge_figure(d, i)


@callback(
    Output("label-lane", "children"),
    Output("inject-lane", "children"),
    Output("alert-lane", "children"),
    Input("selected", "data"),
    Input("injections", "data"),
)
def update_lanes(chan, injections):
    """Scrub-track bands change only with the channel or its injections, not with the cursor."""
    return lanes(current(chan, injections))


@callback(
    Output({"type": "chan", "chan": ALL}, "className"),
    Input("playback-state", "data"),
    Input("selected", "data"),
    Input("injections", "data"),
    State({"type": "chan", "chan": ALL}, "id"),
)
def update_channel_lights(state, selected, injections, ids):
    """Each live channel's light at the cursor (clamped to that channel's length)."""
    classes = []
    for chan in (i["chan"] for i in ids):
        status = channel_status(current(chan, injections), state["cursor"])
        classes.append(f"chan-tile status-{status}" + (" selected" if chan == selected else ""))
    return classes


@callback(
    Output("selected", "data"),
    Input({"type": "chan", "chan": ALL}, "n_clicks"),
    prevent_initial_call=True,
)
def select_channel(clicks):
    if not any(clicks):
        return no_update
    return ctx.triggered_id["chan"]


@callback(
    Output("header-channel", "children"),
    Output("header-mission", "children"),
    Output("craft-channel", "children"),
    Output("craft-name", "children"),
    Output("craft-frame", "src"),
    Output("craft-credit", "children"),
    Input("selected", "data"),
)
def show_selected(chan):
    """Selection changes the model only here, so the 3D view never reloads during playback."""
    craft = LIVE.loc[chan, "spacecraft"]
    return chan, craft, chan, craft, viewer_src(craft), credit(craft)


@callback(
    Output("craft-view", "className"),
    Output("craft-badge", "className"),
    Output("craft-status", "children"),
    Input("playback-state", "data"),
    Input("selected", "data"),
    Input("injections", "data"),
)
def update_craft_status(state, chan, injections):
    """Glow and badge colour follow the selected channel's status at the cursor."""
    status = channel_status(current(chan, injections), state["cursor"])
    return (f"craft-stage status-{status}", f"craft-badge status-{status}", STATUS_WORDS[status])


@callback(
    Output("header-status", "className"),
    Output("header-status", "children"),
    Input("playback-state", "data"),
    Input("injections", "data"),
)
def update_header_status(state, injections):
    """The header pill shows the worst status across every live channel, not just the selected one."""
    status = overall_status(live_data(injections), state["cursor"])
    return (f"status-pill status-{status}",
            [html.Span(className="dot"), html.Span(HEADER_WORDS[status])])


@callback(
    [Output(k, "children") for k in KPI_IDS],
    [Output(f"kpi-count-{k}", "className") for k in COUNTS],
    Input("playback-state", "data"),
    Input("selected", "data"),
    Input("injections", "data"),
)
def update_kpis(state, chan, injections):
    """Model performance of the selected channel over steps 0..cursor."""
    values = kpi_values(selected_metrics(chan, state["cursor"], injections))
    return values + count_classes(values)


@callback(
    Output("drawer-open", "data"),
    Output("inject-drawer", "className"),
    Output("inject-open", "className"),
    Input("inject-open", "n_clicks"),
    Input("inject-close", "n_clicks"),
    State("drawer-open", "data"),
    prevent_initial_call=True,
)
def toggle_drawer(_open, _close, is_open):
    """The header button toggles the drawer; ✕ (or Esc, via assets/keys.js) closes it."""
    is_open = not is_open if ctx.triggered_id == "inject-open" else False
    return (is_open, "drawer open" if is_open else "drawer",
            "inject-open active" if is_open else "inject-open")


@callback(
    Output("inject-count", "children"),
    Output("inject-count", "className"),
    Input("injections", "data"),
)
def update_inject_count(injections):
    total = sum(len(v) for v in (injections or {}).values())
    return str(total), "inject-count active" if total else "inject-count"


@callback(
    Output("inject-kind", "data"),
    Output({"type": "kind", "kind": ALL}, "className"),
    Output("inject-duration", "value"),
    Output("inject-magnitude", "value"),
    Output("inject-magnitude-row", "className"),
    Output("inject-kind-help", "children"),
    Input({"type": "kind", "kind": ALL}, "n_clicks"),
    prevent_initial_call=True,
)
def pick_kind(_clicks):
    """Choosing a type resets duration and magnitude to its defaults."""
    kind = ctx.triggered_id["kind"]
    d = KINDS[kind]
    return (kind, ["kind-btn active" if k == kind else "kind-btn" for k in KINDS],
            d["duration"], d["magnitude"], "field" if d["magnitude"] is not None else "field hidden",
            KIND_HELP[kind])


@callback(
    Output("inject-preview", "figure"),
    Output("inject-start", "children"),
    Output("inject-error", "children"),
    Output("inject-apply", "disabled"),
    Output("inject-chan", "children"),
    Input("drawer-open", "data"),
    Input("playback-state", "data"),
    Input("inject-kind", "data"),
    Input("inject-lead", "value"),
    Input("inject-duration", "value"),
    Input("inject-magnitude", "value"),
    Input("selected", "data"),
    Input("injections", "data"),
)
def update_draft(is_open, state, kind, lead, duration, magnitude, chan, injections):
    """Preview the draft injection on the selected channel; idle while the drawer is closed."""
    if not is_open:
        raise PreventUpdate
    return *draft_view(chan, injections, state["cursor"], kind, lead, duration, magnitude), chan


@callback(
    Output("injections", "data"),
    Input("inject-apply", "n_clicks"),
    Input({"type": "inject-remove", "id": ALL}, "n_clicks"),
    Input("inject-clear", "n_clicks"),
    State("inject-kind", "data"),
    State("inject-lead", "value"),
    State("inject-duration", "value"),
    State("inject-magnitude", "value"),
    State("selected", "data"),
    State("playback-state", "data"),
    State("injections", "data"),
    prevent_initial_call=True,
)
def edit_injections(_apply, _remove, _clear, kind, lead, duration, magnitude, chan, state,
                    injections):
    """Add the drafted injection to the selected channel, or remove one or all of its injections."""
    if not ctx.triggered or not ctx.triggered[0]["value"]:
        return no_update  # new remove buttons appearing, not a click
    injections = dict(injections or {})
    existing = injections.get(chan, [])
    trigger = ctx.triggered_id
    if trigger == "inject-apply":
        d = current(chan, injections)
        draft, _ = draft_injection(kind, at(d, state["cursor"]), lead, duration, magnitude,
                                   existing, len(d["signal"]))
        if draft is None:
            return no_update
        injections[chan] = existing + [draft]
    elif trigger == "inject-clear":
        injections.pop(chan, None)
    else:
        injections[chan] = [j for j in existing if j["id"] != trigger["id"]]
    return injections


RESULT_WORDS = {"pending": "Pending", "watching": "Watching", "detected": "Detected",
                "missed": "Missed"}
RESULT_HELP = {"pending": "Not started yet",
               "watching": "Under way, no alert yet",
               "detected": "Steps from its start to the first alert inside it",
               "missed": "Ended with no alert inside it"}


def result_view(r):
    """(children, className, title) of an injection's status chip; r is an injection_results row."""
    status = r["status"] if r else "pending"
    text = RESULT_WORDS[status]
    if status == "detected":
        text += f" · {r['latency']} steps"
    return text, f"inject-status {status}", RESULT_HELP[status]


def injection_results_by_id(chan, injections, cursor):
    d = current(chan, injections)
    rows = injection_results(d, (injections or {}).get(chan, []), at(d, cursor))
    return {r["id"]: r for r in rows}


def injection_row(j, result):
    end = j["start"] + j["duration"] - 1
    size = "" if j["magnitude"] is None else f" · {j['magnitude']:g}σ"
    text, cls, title = result_view(result)
    return html.Div(className="inject-row", children=[
        html.I(className="dot"),
        html.Div(className="inject-what", children=[
            html.Span(KIND_NAMES[j["kind"]] + size, className="inject-kind"),
            html.Span(f"{j['start']:05d}–{end:05d}", className="inject-steps"),
        ]),
        html.Span(text, id={"type": "inject-status", "id": j["id"]}, className=cls, title=title),
        html.Button("✕", id={"type": "inject-remove", "id": j["id"]}, n_clicks=0,
                    className="inject-remove", title="Remove this injection",
                    **{"aria-label": f"Remove {KIND_NAMES[j['kind']].lower()} at {j['start']}"}),
    ])


@callback(
    Output("inject-list", "children"),
    Output("inject-list-chan", "children"),
    Output("inject-clear", "disabled"),
    Input("injections", "data"),
    Input("selected", "data"),
    State("playback-state", "data"),
)
def update_injection_list(injections, chan, state):
    """The rows change only with the channel or its injections; statuses follow the cursor below."""
    rows = sorted((injections or {}).get(chan, []), key=lambda j: j["start"])
    results = injection_results_by_id(chan, injections, state["cursor"])
    return ([injection_row(j, results.get(j["id"])) for j in rows] if rows
            else empty("Nothing injected yet"), chan, not rows)


@callback(
    Output({"type": "inject-status", "id": ALL}, "children"),
    Output({"type": "inject-status", "id": ALL}, "className"),
    Output({"type": "inject-status", "id": ALL}, "title"),
    Input("playback-state", "data"),
    State("selected", "data"),
    State("injections", "data"),
    State({"type": "inject-status", "id": ALL}, "id"),
)
def update_injection_statuses(state, chan, injections, ids):
    """Each listed injection's status at the cursor; keyed by id so a stale list can't misalign."""
    if not ids:
        return [], [], []
    results = injection_results_by_id(chan, injections, state["cursor"])
    views = [result_view(results.get(i["id"])) for i in ids]
    return [v[0] for v in views], [v[1] for v in views], [v[2] for v in views]


def alert_row(r):
    end = "ongoing" if r["ongoing"] else f"{r['end']:05d}"
    ack = (html.Span("Ack'd", className="ack-done") if r["acked"] else
           html.Button("Ack", id={"type": "ack", "key": r["key"]}, n_clicks=0, className="ack-btn",
                       title="Acknowledge this alert"))
    cls = "alert-row" + (" acked" if r["acked"] else " unacked") + (" ongoing" if r["ongoing"] else "")
    chan = [html.I(className="dot"), r["chan"]]
    if r["injected"]:
        chan.append(html.Span("injected", className="inject-tag",
                              title="This alert overlaps an injected anomaly"))
    return html.Div(className=cls, children=[
        html.Span(chan, className="alert-chan"),
        html.Span(f"{r['start']:05d}"),
        html.Span(end, className="alert-end"),
        html.Span(f"{r['peak']:.2f}"),
        ack,
    ])


@callback(
    Output("alert-rows", "children"),
    Output("header-alerts", "children"),
    Output("header-alerts", "className"),
    Output("ack-all", "disabled"),
    Input("playback-state", "data"),
    Input("acked", "data"),
    Input("injections", "data"),
)
def update_alert_log(state, acked, injections):
    """One row per alert run up to the cursor; unacknowledged ones feed the header bell."""
    rows = alert_log(live_data(injections), state["cursor"], acked)
    open_count = sum(not r["acked"] for r in rows)
    body = [alert_row(r) for r in rows] if rows else empty("No alerts yet")
    return (body, str(open_count), "bell-count active" if open_count else "bell-count",
            open_count == 0)


@callback(
    Output("acked", "data"),
    Input({"type": "ack", "key": ALL}, "n_clicks"),
    Input("ack-all", "n_clicks"),
    State("acked", "data"),
    State("playback-state", "data"),
    State("injections", "data"),
    prevent_initial_call=True,
)
def acknowledge(_rows, _all, acked, state, injections):
    """Acknowledgements persist across scrubbing: a row is keyed by channel and start step."""
    if not ctx.triggered or not ctx.triggered[0]["value"]:
        return no_update  # new Ack buttons appearing, not a click
    if ctx.triggered_id == "ack-all":
        keys = [r["key"] for r in alert_log(live_data(injections), state["cursor"])]
    else:
        keys = [ctx.triggered_id["key"]]
    return sorted(set(acked) | set(keys))


if __name__ == "__main__":
    app.run(debug=True, dev_tools_ui=False)
