"""Mission-control replay dashboard. Run: uv run python dashboard/app.py"""
from dash import Dash, html

from tad.data import load_labels
from tad.replay import channel_catalog

LABELS = load_labels()
CATALOG = channel_catalog(LABELS)
LIVE = CATALOG[CATALOG.model_path.notna()]
CHANNEL = LIVE.index[0]
MISSION = LIVE.loc[CHANNEL, "spacecraft"]

FONTS = "https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&display=swap"

app = Dash(__name__, title="Telemetry anomaly replay", external_stylesheets=[FONTS])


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
        html.Div(id="header-status", className="status-pill status-none",
                 children=[html.Span(className="dot"), html.Span("Waiting for data")]),
        html.Div(className="bell", title="Unacknowledged alerts", children=[
            html.Span("Alerts", className="label"),
            html.Span("0", id="header-alerts", className="bell-count"),
        ]),
    ]),
])

craft = html.Section(className="craft", children=[
    html.Div(id="craft-view", className="craft-stage",
             children=empty("Spacecraft model loads here")),
    html.Div(className="craft-caption", children=[
        html.Span(MISSION, className="craft-name"),
        html.Span(CHANNEL, id="craft-channel", className="craft-badge status-none"),
    ]),
])

telemetry = panel(
    "Telemetry", empty("Press play to stream the test data", id="telemetry-graph"),
    cls="telemetry",
    note=html.Div(className="legend", children=[
        html.Span([html.I(className="swatch line"), "Signal"]),
        html.Span([html.I(className="swatch label-band"), "Labelled anomaly"]),
        html.Span([html.I(className="swatch alert-band"), "Model alert"]),
    ]),
)

status_grid = panel("Channels", html.Div(id="status-grid", className="status-grid"),
                    cls="channels", note=f"{len(LIVE)} of {len(CATALOG)} live")

score = panel("Anomaly score", html.Div(className="score-body", children=[
    empty("No score yet", id="score-graph"),
    html.Div(id="score-gauge", className="gauge"),
]), cls="score")

alert_log = panel("Alert log", html.Div(id="alert-log", className="alert-log",
                                        children=empty("No alerts yet")), cls="alerts")

footer = html.Footer(className="footbar", children=[
    html.Div(id="kpis", className="kpis", children=[
        html.Div([html.Span("—", className="kpi-value"), html.Span("Precision", className="label")]),
        html.Div([html.Span("—", className="kpi-value"), html.Span("Recall", className="label")]),
        html.Div([html.Span("—", className="kpi-value"), html.Span("F0.5", className="label")]),
    ]),
    html.Div(id="playback", className="playback", children=empty("Playback controls")),
    html.Div(className="clock", children=[
        html.Span("Mission step", className="label"),
        html.Span("T+ 00000", id="clock", className="clock-value"),
    ]),
])

app.layout = html.Div(className="shell", children=[
    header,
    html.Main(className="grid", children=[craft, telemetry, status_grid, score, alert_log]),
    footer,
])

if __name__ == "__main__":
    app.run(debug=True, dev_tools_ui=False)
