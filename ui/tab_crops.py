"""Crop map, Prices and Yield-risk tabs (Yield risk includes the LLM explanation of the model, Task D2)."""

from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import Input, Output, State, callback, dcc, html
from dash.exceptions import PreventUpdate

from backend import charts, tools, yield_model
from backend.config import SETTINGS
from backend.data_store import STORE
from backend.districts import CROPS, DISTRICT_BY_NAME, crop_label, district_label
from backend.sample_data import COMMODITY_OF_CROP

from .common import card, chart_card, kpi, num, table_component

map_layout = html.Div([
    dbc.Row([
        dbc.Col(dbc.RadioItems(
            id="map-metric",
            options=[{"label": "Yield (t/ha)", "value": "yield_t_ha"},
                     {"label": "Production (t)", "value": "production_t"},
                     {"label": "Area (ha)", "value": "area_ha"}],
            value="yield_t_ha", inline=True, persistence=True, persistence_type="session",
        ), md=8),
        dbc.Col(dbc.Button([html.I(className="bi bi-download me-1"), "CSV"], id="btn-csv-yields", size="sm",
                           color="secondary", outline=True), md=4, className="text-end"),
    ], className="pt-3 pb-2"),
    html.Div(id="tab-map"),
])
prices_layout = html.Div(id="tab-prices", className="pt-3")
risk_layout = html.Div([
    html.Div([
        dbc.Button([html.I(className="bi bi-stars me-1"), "Explain the model with AI"], id="btn-explain", size="sm",
                   color="primary", className="me-2", style={"background": "#534ab7", "borderColor": "#534ab7"}),
        dbc.Button([html.I(className="bi bi-download me-1"), "CSV"], id="btn-csv-risk", size="sm", color="secondary", outline=True),
    ], className="text-end pt-3"),
    dcc.Loading(html.Div(id="risk-explain", className="mt-2"), type="dot", color="#534ab7"),
    html.Div(id="tab-risk"),
])


def _year_from_filters(flt: dict | None) -> int:
    y0, y1 = STORE.yield_years()
    yrs = (flt or {}).get("years")
    return min(max(int(yrs[1]), y0), y1) if yrs else y1


@callback(
    Output("tab-map", "children"),
    Input("tabs", "active_tab"), Input("dd-district", "value"), Input("dd-crop", "value"),
    Input("radio-lang", "value"), Input("map-metric", "value"), Input("store-filters", "data"),
)
def render_map(active, district, crop, lang, metric, flt):
    if active != "tab-map":
        raise PreventUpdate
    flt = flt or {}
    year = _year_from_filters(flt)
    df = STORE.get_yields(crop, divisions=flt.get("divisions") or None, year_range=(year, year))
    units = {"yield_t_ha": "t/ha", "production_t": "t", "area_ha": "ha"}
    if df.empty:
        return dbc.Alert(f"No {crop} data for {year}", color="secondary")
    df["lat"] = df["district"].map(lambda d: DISTRICT_BY_NAME[d]["lat"])
    df["lon"] = df["district"].map(lambda d: DISTRICT_BY_NAME[d]["lon"])
    df["name_bn"] = df["district"].map(lambda d: DISTRICT_BY_NAME[d]["name_bn"])
    df["yield_t_ha"] = df["yield_t_ha"].round(2)
    fig_map = charts.district_map(df, metric, units[metric], hover_cols=["name_bn", "yield_t_ha", "production_t", "area_ha"])
    hist = STORE.get_yields(crop, district)
    nat = STORE.get_yields(crop)
    head = dbc.Row([
        dbc.Col(kpi(f"{crop_label(crop, lang)} · {year}", f"{num(df['yield_t_ha'].mean(), lang, '{:.2f}')} t/ha",
                    "Mean district yield"), md=4, className="mb-3"),
        dbc.Col(kpi("Total production", f"{num(df['production_t'].sum() / 1e6, lang, '{:.2f}')} Mt",
                    f"{len(df)} districts"), md=4, className="mb-3"),
        dbc.Col(kpi(district_label(district, lang), f"{num(hist[hist['year'] == year]['yield_t_ha'].mean(), lang, '{:.2f}')} t/ha",
                    f"National avg {num(nat[nat['year'] == year]['yield_t_ha'].mean(), lang, '{:.2f}')} t/ha"), md=4, className="mb-3"),
    ])
    geo_note = "" if SETTINGS.geojson_path.exists() else " (district headquarters)"
    return html.Div([
        head,
        dbc.Row([
            dbc.Col(chart_card(fig_map, f"{CROPS[crop]['name']} {year}: {units[metric]} by district{geo_note}"), lg=7),
            dbc.Col([
                chart_card(charts.ranked_bar(df, "district", metric, units[metric]), f"Top districts · {units[metric]} · {year}"),
                chart_card(charts.yield_trend_chart(hist), f"{district}: {CROPS[crop]['name']} yield history"),
            ], lg=5),
        ]),
    ])


@callback(Output("download", "data", allow_duplicate=True), Input("btn-csv-yields", "n_clicks"),
          State("dd-crop", "value"), prevent_initial_call=True)
def download_yields(_n, crop):
    return dcc.send_data_frame(STORE.get_yields(crop).to_csv, f"yields_{crop}.csv", index=False)


@callback(
    Output("tab-prices", "children"),
    Input("tabs", "active_tab"), Input("dd-crop", "value"), Input("radio-lang", "value"), Input("store-filters", "data"),
)
def render_prices(active, crop, lang, flt):
    if active != "tab-prices":
        raise PreventUpdate
    markets = (flt or {}).get("markets") or ["National average"]
    commodity = COMMODITY_OF_CROP[crop]
    df = STORE.get_prices(commodity, markets, days=730)
    info = tools.get_price_trend({"crop": crop, "market": markets[0]}, {"lang": lang})
    hist = STORE.get_prices(commodity, markets[0], days=None)

    def pct(v):
        return "–" if v is None else num(v, lang, "{:+.1f}") + "%"

    kpis = dbc.Row([
        dbc.Col(kpi(f"{CROPS[crop]['price_label']} · {info['market']}", f"Tk {num(info['price_tk_kg'], lang, '{:.2f}')}/kg", info["date"]), md=3, className="mb-3"),
        dbc.Col(kpi("7-day change", pct(info["change_7d_pct"])), md=3, className="mb-3"),
        dbc.Col(kpi("30-day change", pct(info["change_30d_pct"])), md=3, className="mb-3"),
        dbc.Col(kpi("1-year change", pct(info["change_365d_pct"])), md=3, className="mb-3"),
    ])
    return html.Div([
        kpis,
        dbc.Row([
            dbc.Col(chart_card(charts.price_chart(df, markets), f"{commodity.title()} price, last 2 years (Tk/kg)"), lg=8),
            dbc.Col(chart_card(charts.seasonal_chart(hist, lang), f"{commodity.title()}: seasonal price pattern",
                               footer="Above 1 = month is usually more expensive than the yearly average."), lg=4),
        ]),
    ])


@callback(
    Output("tab-risk", "children"),
    Input("tabs", "active_tab"), Input("dd-district", "value"), Input("dd-crop", "value"),
    Input("radio-lang", "value"), Input("store-filters", "data"),
)
def render_risk(active, district, crop, lang, flt):
    if active != "tab-risk":
        raise PreventUpdate
    preds, info = yield_model.predict_current(crop)
    if preds.empty:
        return dbc.Alert(info.get("error", "No prediction available"), color="secondary")
    divisions = (flt or {}).get("divisions") or []
    view = preds[preds["division"].isin(divisions)] if divisions else preds
    m = info.get("metrics", {})
    status_txt = {"in_season": "in season (to date + forecast + analog years)",
                  "upcoming": "not started (analog years only)"}.get(info["status"], info["status"])
    my = preds[preds["district"] == district]
    my_card = None
    if not my.empty:
        r = my.iloc[0]
        drivers = ", ".join(
            f"{yield_model.FEATURE_LABELS.get(d['feature'], (d['feature'], d['feature']))[1 if lang == 'bn' else 0]} "
            f"{num(d['value'], lang)} (normal {num(d['normal'], lang)})" for d in r["drivers"]
        )
        my_card = kpi(
            f"{district_label(district, lang)} · {crop_label(crop, lang)} {info['harvest_year']}",
            f"{num(r['predicted'], lang, '{:.2f}')} t/ha ({num(r['change_pct'], lang, '{:+.1f}')}%)",
            f"Range {num(r['low'], lang, '{:.2f}')}–{num(r['high'], lang, '{:.2f}')} · 5-yr avg {num(r['avg_5yr'], lang, '{:.2f}')}"
            f" · Risk {r['risk']} · Drivers: {drivers}",
        )
    counts = view["risk"].value_counts()
    head = dbc.Row([
        dbc.Col(my_card, lg=6, className="mb-3"),
        dbc.Col(kpi("Districts at risk", f"{counts.get('High', 0)} high · {counts.get('Moderate', 0)} moderate",
                    f"Season {info['start']} → {info['end']} · {status_txt}"), lg=3, className="mb-3"),
        dbc.Col(kpi("Random forest accuracy (holdout)", f"±{m.get('mae_t_ha', '–')} t/ha",
                    f"R² {m.get('r2', '–')} · naive ±{m.get('mae_baseline_t_ha', '–')} · gradient boosting "
                    f"±{m.get('mae_gradient_boosting_t_ha', '–')} · test {m.get('test_years')}"), lg=3, className="mb-3"),
    ])
    map_df = view.copy()
    map_df["risk"] = map_df["risk"].astype(str)
    fig_map = charts.district_map(map_df, "risk", "Risk", hover_cols=["predicted", "avg_5yr", "change_pct"],
                                  discrete_colors=charts.RISK_COLOR)
    table = view[["district", "division", "predicted", "low", "high", "avg_5yr", "change_pct", "risk"]].rename(
        columns={"predicted": "Predicted t/ha", "low": "Low", "high": "High", "avg_5yr": "5-yr avg",
                 "change_pct": "Change %", "risk": "Risk"})
    name = CROPS[crop]["name"]
    return html.Div([
        head,
        dbc.Row([
            dbc.Col(chart_card(fig_map, f"{name} {info['harvest_year']}: yield risk by district"), lg=6),
            dbc.Col([
                chart_card(charts.change_bar(view), f"{name}: most affected districts (% vs 5-year average)"),
                chart_card(charts.importance_chart(info.get("importance", []), yield_model.FEATURE_LABELS, lang),
                           f"{name}: what drives the model (permutation importance)"),
            ], lg=6),
        ]),
        card("All districts", table_component(table, 64)),
    ])


@callback(Output("risk-explain", "children"), Input("btn-explain", "n_clicks"),
          State("dd-district", "value"), State("dd-crop", "value"), State("radio-lang", "value"), prevent_initial_call=True)
def explain_model(_n, district, crop, lang):
    res = yield_model.explain_prediction(crop, district, lang)
    tag = f"AI · {res['model']}" if res["mode"] == "llm" else "Rule-based (AI not available)"
    return dbc.Card(dbc.CardBody([dcc.Markdown(res["markdown"], className="ai-response"),
                                  html.Div(tag, className="ai-meta")]), className="mb-3")


@callback(Output("download", "data", allow_duplicate=True), Input("btn-csv-risk", "n_clicks"),
          State("dd-crop", "value"), prevent_initial_call=True)
def download_risk(_n, crop):
    preds, _ = yield_model.predict_current(crop)
    return dcc.send_data_frame(preds.drop(columns=["drivers"]).to_csv, f"yield_risk_{crop}.csv", index=False)
