import os
import pandas as pd
import plotly.graph_objects as go
import dash_bootstrap_components as dbc
from plotly.subplots import make_subplots
from dash import Dash, dcc, html, dash_table, Input, Output, State
from config import CACHE_DIR, CAPACITY_PROXY, HOTELS, LEADS

DAILY_PATH = CACHE_DIR + "/daily_demand.csv"
FCST_PATH = CACHE_DIR + "/dashboard_forecast.csv"
for p in (DAILY_PATH, FCST_PATH):
    if not os.path.exists(p):
        raise SystemExit(f"Missing {p}. Run `python main.py` first.")

daily = pd.read_csv(DAILY_PATH, parse_dates=["stay_date"])
fcst = pd.read_csv(FCST_PATH, parse_dates=["stay_date"])

# Estimated from a screenshot of getrevopt.com, not official brand values
PALETTE = {
    "bg": "#101010",
    "card_bg": "#1B1816",
    "border": "#2A2420",
    "text": "#ECECE8",
    "muted": "#91908E",
    "primary": "#E25A20",
    "secondary": "#7FB2D9",
    "alert": "#E5484D",
}
COLORS = {"City Hotel": PALETTE["primary"], "Resort Hotel": PALETTE["secondary"]}
MODEL_COLOR, BASE_COLOR = PALETTE["primary"], PALETTE["muted"]
BAND_FILL = "rgba(226,90,32,0.18)"

app = Dash(__name__, external_stylesheets=[dbc.themes.DARKLY])
app.title = "Hotel Demand Forecast"

TAB_STYLE = {"backgroundColor": PALETTE["bg"], "color": PALETTE["muted"],
             "border": f"1px solid {PALETTE['border']}", "padding": "10px"}
TAB_SELECTED = {"backgroundColor": PALETTE["card_bg"], "color": PALETTE["text"],
                "border": f"1px solid {PALETTE['border']}",
                "borderTop": f"2px solid {PALETTE['primary']}", "padding": "10px"}
CARD_STYLE = {"backgroundColor": PALETTE["card_bg"], "border": f"1px solid {PALETTE['border']}"}


def style_axes_and_layout(fig):
    fig.update_layout(template="plotly_dark", paper_bgcolor=PALETTE["bg"], plot_bgcolor=PALETTE["bg"],
                      font=dict(color=PALETTE["text"]), hovermode="x unified")
    fig.update_xaxes(gridcolor=PALETTE["border"])
    fig.update_yaxes(gridcolor=PALETTE["border"])
    return fig


def kpi_card(title, value_id):
    return dbc.Col(dbc.Card(dbc.CardBody([
        html.Div(title, style={"color": PALETTE["muted"]}, className="small"),
        html.H4(id=value_id, className="mb-0", style={"color": PALETTE["text"]}),
    ]), style=CARD_STYLE), md=3)


def get_forecast(hotel, lead):
    return fcst[(fcst["hotel"] == hotel) & (fcst["lead"] == lead)].sort_values("stay_date")


def table_frame(g):
    return pd.DataFrame({
        "Date": g["stay_date"].dt.strftime("%Y-%m-%d"),
        "Actual": g["rooms_occupied"].round(0),
        "Predicted": g["pred_pickup"].round(1),
        "Error": g["error"].round(1),
        "Low": g["lo"].round(1),
        "High": g["hi"].round(1),
    })


tab_history = dbc.Container([
    html.Br(),
    dbc.Row([
        dbc.Col(
            dcc.Checklist(
                id="hist-hotels",
                options=[{"label": f" {h}", "value": h} for h in HOTELS],
                value=["City Hotel"],
                inline=True,
                inputStyle={"marginLeft": "12px"},
                labelStyle={"color": PALETTE["text"]},
            ),
            md=6,
        ),
        dbc.Col(
            dcc.Checklist(
                id="hist-capacity",
                options=[{"label": " Show capacity line (observed maximum)", "value": "cap"}],
                value=["cap"],
                labelStyle={"color": PALETTE["text"]},
            ),
            md=6,
        ),
    ]),
    dcc.Graph(id="hist-graph", style={"height": "560px"}),
], fluid=True)


tab_forecast = dbc.Container([
    html.Br(),
    dbc.Row([
        dbc.Col([
            html.Label("Hotel"),
            dcc.Dropdown(id="fc-hotel", options=HOTELS, value=HOTELS[0], clearable=False,
                         style={"color": "#101010"}),
        ], md=3),
        dbc.Col([
            html.Label("Forecasted this many days before the stay"),
            dcc.Dropdown(id="fc-lead", options=LEADS, value=30, clearable=False,
                         style={"color": "#101010"}),
        ], md=3),
        dbc.Col(
            dcc.Checklist(
                id="fc-baseline",
                options=[{"label": " Show pickup-ratio baseline", "value": "base"}],
                value=["base"],
                labelStyle={"color": PALETTE["text"]},
            ),
            md=3, className="pt-4",
        ),
        dbc.Col(
            dbc.Button("View data", id="fc-open", outline=True, className="view-data-btn"),
            md=3, className="pt-3 text-end",
        ),
    ], className="mb-3"),
    dbc.Row([
        kpi_card("MAE (rooms)", "kpi-mae"),
        kpi_card("Bias (predicted minus actual)", "kpi-bias"),
        kpi_card("Actuals inside band*", "kpi-cover"),
        kpi_card("MAE vs pickup-ratio baseline", "kpi-vs"),
    ], className="mb-3"),
    dcc.Graph(id="fc-graph", style={"height": "680px"}),
    html.Div("*In-sample: the band offsets come from these same errors.",
             style={"color": PALETTE["muted"]}, className="small"),
    dbc.Modal([
        dbc.ModalHeader(dbc.ModalTitle("Forecast data"), style={"backgroundColor": PALETTE["card_bg"]}),
        dbc.ModalBody(
            dash_table.DataTable(
                id="fc-table", page_action="none", sort_action="native", fixed_rows={"headers": True},
                style_table={"height": "60vh", "overflowY": "auto"},
                style_cell={"textAlign": "right", "padding": "4px 10px",
                            "border": f"1px solid {PALETTE['border']}"},
                style_header={"fontWeight": "bold", "backgroundColor": PALETTE["card_bg"],
                              "color": PALETTE["text"]},
                style_data={"backgroundColor": PALETTE["bg"], "color": PALETTE["text"]},
                style_data_conditional=[
                    {"if": {"filter_query": "{Error} > 10"}, "backgroundColor": "rgba(229,72,77,0.25)"},
                    {"if": {"filter_query": "{Error} < -10"}, "backgroundColor": "rgba(127,178,217,0.25)"},
                ],
            ),
            style={"backgroundColor": PALETTE["bg"]},
        ),
        dbc.ModalFooter([
            html.Span("Red: over-forecast by more than 10 rooms. Blue: under-forecast by more than 10.",
                      style={"color": PALETTE["muted"]}, className="small me-auto"),
            dbc.Button("Download CSV", id="fc-download-btn", color="secondary"),
            dcc.Download(id="fc-download"),
        ], style={"backgroundColor": PALETTE["card_bg"]}),
    ], id="fc-modal", size="xl", scrollable=True, is_open=False),
], fluid=True)

app.layout = dbc.Container([
    html.H3("Hotel Demand Forecast", className="mt-3", style={"color": PALETTE["text"]}),
    html.P("Rooms sold per stay date. Forecasts are out-of-sample backtest results, January to August 2017.",
           style={"color": PALETTE["muted"]}),
    dcc.Tabs([
        dcc.Tab(label="Historical trend", children=tab_history, style=TAB_STYLE, selected_style=TAB_SELECTED),
        dcc.Tab(label="Forecast", children=tab_forecast, style=TAB_STYLE, selected_style=TAB_SELECTED),
    ]),
], fluid=True, style={"maxWidth": "1300px", "backgroundColor": PALETTE["bg"],
                      "color": PALETTE["text"], "minHeight": "100vh"})


@app.callback(Output("hist-graph", "figure"),
              Input("hist-hotels", "value"), Input("hist-capacity", "value"))
def update_history(hotels, cap_opt):
    fig = go.Figure()
    for h in hotels:
        g = daily[daily["hotel"] == h]
        fig.add_scatter(x=g["stay_date"], y=g["rooms_occupied"], name=h,
                        mode="lines", line=dict(color=COLORS[h]))
        if "cap" in cap_opt:
            fig.add_scatter(x=[g["stay_date"].min(), g["stay_date"].max()],
                            y=[CAPACITY_PROXY[h]] * 2, name=f"{h} capacity",
                            mode="lines", line=dict(color=COLORS[h], dash="dash", width=1))
    fig.update_layout(
        title="Rooms occupied per night", yaxis_title="Rooms occupied",
        xaxis=dict(
            rangeslider=dict(visible=True),
            rangeselector=dict(
                bgcolor=PALETTE["card_bg"], activecolor=PALETTE["primary"],
                font=dict(color=PALETTE["text"]),
                buttons=[
                    dict(count=1, label="1m", step="month", stepmode="backward"),
                    dict(count=3, label="3m", step="month", stepmode="backward"),
                    dict(count=6, label="6m", step="month", stepmode="backward"),
                    dict(count=1, label="1y", step="year", stepmode="backward"),
                    dict(step="all", label="All"),
                ]),
        ),
    )
    return style_axes_and_layout(fig)


@app.callback(Output("fc-graph", "figure"), Output("fc-table", "data"), Output("fc-table", "columns"),
              Output("kpi-mae", "children"), Output("kpi-bias", "children"),
              Output("kpi-cover", "children"), Output("kpi-vs", "children"),
              Input("fc-hotel", "value"), Input("fc-lead", "value"), Input("fc-baseline", "value"))
def update_forecast(hotel, lead, base_opt):
    g = get_forecast(hotel, lead)

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28],
                        vertical_spacing=0.05,
                        subplot_titles=("Actual vs predicted", "Error (predicted minus actual)"))
    fig.add_scatter(x=g["stay_date"], y=g["hi"], mode="lines", line=dict(width=0),
                    showlegend=False, hoverinfo="skip", row=1, col=1)
    fig.add_scatter(x=g["stay_date"], y=g["lo"], mode="lines", line=dict(width=0), fill="tonexty",
                    fillcolor=BAND_FILL, name="Nominal 90% band", row=1, col=1)
    fig.add_scatter(x=g["stay_date"], y=g["rooms_occupied"], name="Actual", mode="lines",
                    line=dict(color=PALETTE["text"], width=1.6), row=1, col=1)
    fig.add_scatter(x=g["stay_date"], y=g["pred_pickup"], name="Pickup model", mode="lines",
                    line=dict(color=MODEL_COLOR, width=1.6), row=1, col=1)
    if "base" in base_opt:
        fig.add_scatter(x=g["stay_date"], y=g["pred_ratio"], name="Pickup-ratio baseline", mode="lines",
                        line=dict(color=BASE_COLOR, width=1, dash="dot"), row=1, col=1)
    fig.add_hline(y=CAPACITY_PROXY[hotel], line_dash="dash", line_color=PALETTE["alert"],
                  annotation_text="capacity proxy", row=1, col=1)

    bar_colors = [PALETTE["alert"] if e > 0 else PALETTE["secondary"] for e in g["error"]]
    fig.add_bar(x=g["stay_date"], y=g["error"], marker_color=bar_colors, name="Error",
                showlegend=False, row=2, col=1)
    fig.update_yaxes(title_text="Rooms", row=1, col=1)
    fig.update_yaxes(title_text="Rooms", row=2, col=1)
    fig.update_layout(title=f"{hotel}: forecast made {lead} days before each stay date",
                      legend=dict(orientation="h", y=1.1))
    fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.05), row=2, col=1)
    style_axes_and_layout(fig)

    mae = g["error"].abs().mean()
    base_mae = (g["pred_ratio"] - g["rooms_occupied"]).abs().mean()
    cover = ((g["rooms_occupied"] >= g["lo"]) & (g["rooms_occupied"] <= g["hi"])).mean()
    t = table_frame(g)
    columns = [{"name": c, "id": c} for c in t.columns]
    return (fig, t.to_dict("records"), columns,
            f"{mae:.1f}", f"{g['error'].mean():+.1f}", f"{cover:.0%}",
            f"{(1 - mae / base_mae):.0%} lower")


@app.callback(Output("fc-modal", "is_open"), Input("fc-open", "n_clicks"),
              State("fc-modal", "is_open"), prevent_initial_call=True)
def toggle_modal(n, is_open):
    return not is_open


@app.callback(Output("fc-download", "data"), Input("fc-download-btn", "n_clicks"),
              State("fc-hotel", "value"), State("fc-lead", "value"), prevent_initial_call=True)
def download(n, hotel, lead):
    t = table_frame(get_forecast(hotel, lead))
    return dcc.send_data_frame(t.to_csv, f"forecast_{hotel.replace(' ', '_')}_lead{lead}.csv", index=False)


if __name__ == "__main__":
    app.run(debug=True)