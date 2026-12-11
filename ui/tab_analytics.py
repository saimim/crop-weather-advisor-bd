"""Analytics (exploration) tab: heatmap / correlation, distribution, animated map, 3D surface, sunburst,
drill-down stacked bar and regression scatter with confidence band. Every chart follows the global filters."""

from __future__ import annotations

from functools import lru_cache

import dash_bootstrap_components as dbc
import pandas as pd
from dash import Input, Output, State, callback, ctx, dcc, html, no_update
from dash.exceptions import PreventUpdate

from backend import charts_analytics as ca
from backend.data_store import STORE
from backend.districts import CROPS
from backend.features import FEATURE_COLUMNS, season_features
from backend.query_engine import filtered_frame
from backend.yield_model import FEATURE_LABELS

from .common import chart_card

METRIC_OPTIONS = [{"label": v, "value": k} for k, v in ca.METRIC_LABELS.items()]
FEATURE_OPTIONS = [{"label": FEATURE_LABELS[f][0], "value": f} for f in FEATURE_COLUMNS]

layout = html.Div([
    dbc.Row([
        dbc.Col([html.Div("Weather variable", className="nav-label"),
                 dcc.Dropdown(METRIC_OPTIONS, "rain_mm", id="an-metric", clearable=False,
                              persistence=True, persistence_type="session")], md=3),
        dbc.Col([html.Div("Heatmap", className="nav-label"),
                 dbc.RadioItems(id="an-heat-mode", options=[{"label": "Month × division", "value": "monthly"},
                                                              {"label": "Correlation matrix", "value": "corr"}],
                                value="monthly", inline=True, persistence=True, persistence_type="session")], md=4),
        dbc.Col([html.Div("Distribution", className="nav-label"),
                 dbc.RadioItems(id="an-dist-kind", options=[{"label": "Box plot", "value": "box"},
                                                             {"label": "Violin plot", "value": "violin"}],
                                value="box", inline=True, persistence=True, persistence_type="session")], md=3),
        dbc.Col([html.Div("Regression x-axis", className="nav-label"),
                 dcc.Dropdown(FEATURE_OPTIONS, "flower_heat_days", id="an-feature", clearable=False,
                              persistence=True, persistence_type="session")], md=2),
    ], className="pt-3 pb-2 g-2"),
    dcc.Store(id="store-drill", data=None),
    dbc.Row([dbc.Col(dcc.Loading(html.Div(id="an-heat")), lg=6), dbc.Col(dcc.Loading(html.Div(id="an-dist")), lg=6)]),
    dbc.Row([dbc.Col(dcc.Loading(html.Div(id="an-anim")), lg=6), dbc.Col(dcc.Loading(html.Div(id="an-3d")), lg=6)]),
    dbc.Row([
        dbc.Col(dcc.Loading(html.Div(id="an-sun")), lg=5),
        dbc.Col([
            html.Div(dbc.Button("← All divisions", id="btn-drill-back", size="sm", color="secondary", outline=True,
                                className="mb-1"), id="drill-back-wrap", style={"display": "none"}),
            dcc.Loading(html.Div(id="an-drill")),
        ], lg=7),
    ]),
    dbc.Row([dbc.Col(dcc.Loading(html.Div(id="an-reg")), lg=12)]),
])


def _weather(flt: dict | None) -> pd.DataFrame:
    f = flt or {}
    yrs = f.get("years")
    return filtered_frame("weather", {"division": f.get("divisions") or None},
                          {"date": (f"{yrs[0]}-01-01", f"{yrs[1]}-12-31")} if yrs else None, observed_only=True)


def _scope(flt: dict | None) -> str:
    f = flt or {}
    div = ", ".join(f["divisions"]) if f.get("divisions") else "all divisions"
    yrs = f"{f['years'][0]}–{f['years'][1]}" if f.get("years") else "all years"
    return f"{div}, {yrs}"


@callback(Output("an-heat", "children"), Input("tabs", "active_tab"), Input("an-heat-mode", "value"),
          Input("an-metric", "value"), Input("store-filters", "data"))
def render_heat(active, mode, metric, flt):
    if active != "tab-analytics":
        raise PreventUpdate
    w = _weather(flt)
    if mode == "corr":
        return chart_card(ca.correlation_matrix(w), f"Correlation between daily weather variables ({_scope(flt)})")
    return chart_card(ca.monthly_heatmap(w, metric), f"{ca.METRIC_LABELS[metric]}: monthly pattern by division ({_scope(flt)})")


@callback(Output("an-dist", "children"), Input("tabs", "active_tab"), Input("an-dist-kind", "value"),
          Input("an-metric", "value"), Input("store-filters", "data"))
def render_dist(active, kind, metric, flt):
    if active != "tab-analytics":
        raise PreventUpdate
    w = _weather(flt)
    label = "Box plot" if kind == "box" else "Violin plot"
    return chart_card(ca.distribution(w, metric, kind), f"{label}: daily {ca.METRIC_LABELS[metric].lower()} by division ({_scope(flt)})")


@callback(Output("an-anim", "children"), Input("tabs", "active_tab"), Input("an-metric", "value"), Input("store-filters", "data"))
def render_anim(active, metric, flt):
    if active != "tab-analytics":
        raise PreventUpdate
    return chart_card(ca.animated_monthly_map(_weather(flt), metric),
                      f"Animated map: monthly {ca.METRIC_LABELS[metric].lower()} per district — press ▶ or drag the month slider")


@callback(Output("an-3d", "children"), Input("tabs", "active_tab"), Input("an-metric", "value"), Input("store-filters", "data"))
def render_3d(active, metric, flt):
    if active != "tab-analytics":
        raise PreventUpdate
    return chart_card(ca.surface_3d(_weather(flt), metric),
                      f"3D seasonal landscape: {ca.METRIC_LABELS[metric].lower()} by week and latitude — drag to rotate")


@callback(Output("an-sun", "children"), Input("tabs", "active_tab"), Input("dd-crop", "value"), Input("store-filters", "data"))
def render_sun(active, crop, flt):
    if active != "tab-analytics":
        raise PreventUpdate
    y0, y1 = STORE.yield_years()
    yrs = (flt or {}).get("years")
    year = min(max(int(yrs[1]), y0), y1) if yrs else y1
    y = STORE.get_yields(crop, divisions=(flt or {}).get("divisions") or None, year_range=(year, year))
    return chart_card(ca.production_sunburst(y, CROPS[crop]["name"]),
                      f"{CROPS[crop]['name']} production {year}: division → district (click to zoom)")


@callback(Output("store-drill", "data"), Input("drill-graph", "clickData"), Input("btn-drill-back", "n_clicks"),
          State("store-drill", "data"), prevent_initial_call=True)
def drill(click, _back, current):
    if ctx.triggered_id == "btn-drill-back":
        return None
    if current or not click:
        return no_update  # already at district level
    return click["points"][0]["x"]


@callback(Output("an-drill", "children"), Output("drill-back-wrap", "style"),
          Input("tabs", "active_tab"), Input("store-drill", "data"), Input("store-filters", "data"))
def render_drill(active, division, flt):
    if active != "tab-analytics":
        raise PreventUpdate
    y0, y1 = STORE.yield_years()
    yrs = (flt or {}).get("years")
    year = min(max(int(yrs[1]), y0), y1) if yrs else y1
    y = STORE.get_yields(None, divisions=(flt or {}).get("divisions") or None, year_range=(year, year))
    names = {k: v["name"] for k, v in CROPS.items()}
    title = f"Crop production {year} in {division} by district" if division else f"Crop production {year} by division (stacked by crop)"
    card = chart_card(ca.drilldown_bar(y, division, names), title, graph_id="drill-graph")
    return card, ({"display": "block"} if division else {"display": "none"})


@lru_cache(maxsize=16)
def _regression_frame(crop: str, ref) -> pd.DataFrame:
    w = STORE.get_all_weather(observed_only=True)
    y = STORE.get_yields(crop)
    rows = []
    for hy in sorted(y["year"].unique()):
        f = season_features(w, crop, int(hy))
        if not f.empty:
            f["year"] = int(hy)
            rows.append(f)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows).merge(y[["district", "division", "year", "yield_t_ha"]], on=["district", "year"])


@callback(Output("an-reg", "children"), Input("tabs", "active_tab"), Input("dd-crop", "value"),
          Input("an-feature", "value"), Input("store-filters", "data"))
def render_reg(active, crop, feature, flt):
    if active != "tab-analytics":
        raise PreventUpdate
    d = _regression_frame(crop, STORE.reference_date)
    divs = (flt or {}).get("divisions")
    if divs and not d.empty:
        d = d[d["division"].isin(divs)]
    note = "Yields are demo data generated from weather, so this shows the method, not a real-world finding." \
        if "yields" in STORE.synthetic_parts() else None
    return chart_card(
        ca.regression_scatter(d, feature, "yield_t_ha", FEATURE_LABELS[feature][0], "Yield (t/ha)"),
        f"{CROPS[crop]['name']}: yield vs {FEATURE_LABELS[feature][0].lower()} — OLS fit with 95% confidence band",
        footer=note,
    )
