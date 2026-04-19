# app/dashboard.py
# Save this file inside your  app/  folder
# Run with:  python app/dashboard.py
# Then open:  http://127.0.0.1:8050

import sys
import os
# Make sure Python can find the project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output, dash_table
from scipy import stats
import warnings

warnings.filterwarnings("ignore")

# ── Load data ─────────────────────────────────────────────────────────────
df = pd.read_csv("data/climate_clean.csv")
df["date"] = pd.to_datetime(df["date"])

yearly = df.groupby("year").agg(
    avg_temp   = ("temperature", "mean"),
    total_rain = ("rainfall",    "sum"),
    avg_humid  = ("humidity",    "mean"),
    avg_wind   = ("wind_speed",  "mean")
).reset_index()

LABELS = {
    "temperature": "Temperature (°C)",
    "rainfall"   : "Rainfall (mm)",
    "humidity"   : "Humidity (%)",
    "wind_speed" : "Wind Speed (km/h)"
}

SEASON_COLORS = {
    "Winter": "#3B8BD4", "Spring": "#63991A",
    "Summer": "#E8593C", "Autumn": "#BA7517"
}

CARD = {
    "background"  : "#ffffff",
    "borderRadius": "12px",
    "padding"     : "20px",
    "marginBottom": "0",
    "boxShadow"   : "0 2px 8px rgba(0,0,0,0.08)"
}

# ── App ───────────────────────────────────────────────────────────────────
app = Dash(__name__, title="Climate Trend Analyzer")

app.layout = html.Div([

    # ── Header ────────────────────────────────────────────────────────────
    html.Div([
        html.H1("🌍 Climate Trend Analyzer",
                style={"margin": 0, "color": "#fff", "fontSize": "26px"}),
        html.P("30-Year Historical Climate Analysis Dashboard",
               style={"margin": "4px 0 0", "color": "#ccc", "fontSize": "13px"})
    ], style={
        "background" : "#1a1a2e",
        "padding"    : "22px 32px",
        "marginBottom": "20px"
    }),

    # ── Filters ───────────────────────────────────────────────────────────
    html.Div([
        html.Div([
            html.Label("Year Range", style={"fontWeight": "600", "fontSize": "13px"}),
            dcc.RangeSlider(
                id="year-slider",
                min=int(df["year"].min()),
                max=int(df["year"].max()),
                value=[int(df["year"].min()), int(df["year"].max())],
                marks={yr: str(yr) for yr in range(
                    int(df["year"].min()), int(df["year"].max()) + 1, 5)},
                tooltip={"placement": "bottom", "always_visible": True}
            )
        ], style={"flex": "2", "paddingRight": "24px"}),

        html.Div([
            html.Label("Variable", style={"fontWeight": "600", "fontSize": "13px"}),
            dcc.Dropdown(
                id="variable-dropdown",
                options=[{"label": v, "value": k} for k, v in LABELS.items()],
                value="temperature",
                clearable=False
            )
        ], style={"flex": "1"})
    ], style={
        "display"   : "flex",
        "alignItems": "flex-end",
        "padding"   : "0 32px 16px"
    }),

    # ── KPI row ───────────────────────────────────────────────────────────
    html.Div(id="kpi-row", style={
        "display": "flex", "gap": "16px", "padding": "0 32px 16px"
    }),

    # ── Charts row 1 ──────────────────────────────────────────────────────
    html.Div([
        html.Div([dcc.Graph(id="trend-chart")],
                 style={**CARD, "flex": "2"}),
        html.Div([dcc.Graph(id="seasonal-chart")],
                 style={**CARD, "flex": "1"})
    ], style={"display": "flex", "gap": "16px", "padding": "0 32px"}),

    # ── Charts row 2 ──────────────────────────────────────────────────────
    html.Div([
        html.Div([dcc.Graph(id="anomaly-chart")],
                 style={**CARD, "flex": "1"}),
        html.Div([dcc.Graph(id="heatmap-chart")],
                 style={**CARD, "flex": "1"})
    ], style={
        "display"  : "flex", "gap": "16px",
        "padding"  : "0 32px", "marginTop": "16px"
    }),

    # ── Summary table ─────────────────────────────────────────────────────
    html.Div([
        html.H3("📋 Yearly Summary Table",
                style={"marginBottom": "12px", "color": "#333", "fontSize": "16px"}),
        html.Div(id="summary-table")
    ], style={**CARD, "margin": "16px 32px 32px"})

], style={
    "fontFamily": "'Segoe UI', sans-serif",
    "background": "#eef0f2",
    "minHeight" : "100vh"
})


# ── Single callback updates everything ────────────────────────────────────
@app.callback(
    Output("kpi-row",        "children"),
    Output("trend-chart",    "figure"),
    Output("seasonal-chart", "figure"),
    Output("anomaly-chart",  "figure"),
    Output("heatmap-chart",  "figure"),
    Output("summary-table",  "children"),
    Input("year-slider",       "value"),
    Input("variable-dropdown", "value")
)
def update_dashboard(year_range, variable):

    # Filter
    mask = (df["year"] >= year_range[0]) & (df["year"] <= year_range[1])
    dff  = df[mask].copy()
    yf   = yearly[(yearly["year"] >= year_range[0]) &
                  (yearly["year"] <= year_range[1])].copy()

    label = LABELS[variable]

    # ── KPI cards ─────────────────────────────────────────────────────────
    vals  = dff[variable]
    kpis  = [
        ("📊 Mean",    f"{vals.mean():.2f}",  label),
        ("📈 Maximum", f"{vals.max():.2f}",   label),
        ("📉 Minimum", f"{vals.min():.2f}",   label),
        ("📐 Std Dev", f"{vals.std():.2f}",   label),
    ]
    kpi_cards = [
        html.Div([
            html.P(title,  style={"margin": 0, "color": "#666", "fontSize": "12px"}),
            html.H2(value, style={"margin": "4px 0", "color": "#1a1a2e", "fontSize": "24px"}),
            html.P(unit,   style={"margin": 0, "color": "#999", "fontSize": "11px"})
        ], style={
            "background"  : "#fff",
            "borderRadius": "10px",
            "padding"     : "14px",
            "flex"        : "1",
            "boxShadow"   : "0 2px 6px rgba(0,0,0,0.07)",
            "borderLeft"  : "4px solid #E8593C"
        })
        for title, value, unit in kpis
    ]

    # ── Trend chart ───────────────────────────────────────────────────────
    yv      = dff.groupby("year")[variable].mean().reset_index()
    rolling = yv[variable].rolling(3, center=True).mean()

    fig_trend = go.Figure()
    fig_trend.add_trace(go.Bar(
        x=yv["year"], y=yv[variable],
        name="Yearly Avg", marker_color="rgba(59,139,212,0.55)"
    ))
    fig_trend.add_trace(go.Scatter(
        x=yv["year"], y=rolling,
        mode="lines", name="3-Year Rolling Avg",
        line=dict(color="#E8593C", width=2.5)
    ))
    fig_trend.update_layout(
        title=f"Yearly {label} Trend",
        height=350, plot_bgcolor="#fff", paper_bgcolor="#fff"
    )

    # ── Seasonal chart ────────────────────────────────────────────────────
    season_order = ["Winter", "Spring", "Summer", "Autumn"]
    dff["season"] = pd.Categorical(dff["season"], categories=season_order, ordered=True)
    seasonal = dff.groupby("season", observed=True)[variable].mean().reset_index()

    fig_season = px.bar(
        seasonal, x="season", y=variable,
        title=f"Seasonal {label}",
        color="season", color_discrete_map=SEASON_COLORS
    )
    fig_season.update_layout(
        height=350, showlegend=False,
        plot_bgcolor="#fff", paper_bgcolor="#fff"
    )

    # ── Anomaly chart ─────────────────────────────────────────────────────
    mon = dff.resample("ME", on="date")[variable].mean().reset_index()
    mon.columns = ["date", "val"]
    mon["val"]  = mon["val"].fillna(mon["val"].mean())
    mon["z"]    = stats.zscore(mon["val"])
    mon["flag"] = mon["z"].abs() > 2.5

    fig_anom = go.Figure()
    fig_anom.add_trace(go.Scatter(
        x=mon["date"], y=mon["val"],
        mode="lines", name="Monthly Avg",
        line=dict(color="#aaa", width=1)
    ))
    flagged = mon[mon["flag"]]
    if len(flagged) > 0:
        fig_anom.add_trace(go.Scatter(
            x=flagged["date"], y=flagged["val"],
            mode="markers", name="Anomaly",
            marker=dict(color="#E24B4A", size=9, symbol="x-open",
                        line=dict(width=2))
        ))
    fig_anom.update_layout(
        title="Anomaly Detection",
        height=350, plot_bgcolor="#fff", paper_bgcolor="#fff"
    )

    # ── Heatmap ───────────────────────────────────────────────────────────
    pivot = dff.groupby(["year", "month"])[variable].mean().unstack()
    fig_heatmap = px.imshow(
        pivot,
        title=f"Month × Year {label} Heatmap",
        color_continuous_scale="RdYlBu_r",
        labels={"x": "Month", "y": "Year", "color": label},
        aspect="auto"
    )
    fig_heatmap.update_layout(height=350, paper_bgcolor="#fff")

    # ── Table ─────────────────────────────────────────────────────────────
    tdf = yf.round(2).copy()
    tdf.columns = ["Year", "Avg Temp (°C)", "Total Rain (mm)",
                   "Avg Humidity (%)", "Avg Wind (km/h)"]
    table = dash_table.DataTable(
        data=tdf.to_dict("records"),
        columns=[{"name": c, "id": c} for c in tdf.columns],
        sort_action="native",
        filter_action="native",
        page_size=10,
        style_cell={
            "textAlign": "center", "padding": "8px",
            "fontFamily": "Segoe UI", "fontSize": "13px"
        },
        style_header={
            "backgroundColor": "#1a1a2e", "color": "white", "fontWeight": "bold"
        },
        style_data_conditional=[{
            "if": {"row_index": "odd"},
            "backgroundColor": "#f5f7fa"
        }]
    )

    return kpi_cards, fig_trend, fig_season, fig_anom, fig_heatmap, table


# ── Entry point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Dashboard running at:  http://127.0.0.1:8050")
    app.run(debug=True)
