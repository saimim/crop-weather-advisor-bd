"""Weather tab: KPIs vs normal, rule-based advisories, crop-stage strip, temperature and rain charts."""

from __future__ import annotations

from datetime import timedelta

import dash_bootstrap_components as dbc
import pandas as pd
from dash import Input, Output, callback, html
from dash.exceptions import PreventUpdate

from backend import charts, rule_engine
from backend.crop_calendar import CALENDAR, current_or_next_season, get_stage, season_name_for_date
from backend.data_store import STORE
from backend.districts import BN_DIGITS, crop_label, district_label

from .common import card, chart_card, kpi, num, severity_badge, t

layout = html.Div(id="tab-weather", className="pt-3")


@callback(
    Output("tab-weather", "children"),
    Input("tabs", "active_tab"),
    Input("dd-district", "value"),
    Input("dd-crop", "value"),
    Input("radio-lang", "value"),
    Input("store-filters", "data"),
)
def render_weather(active, district, crop, lang, flt):
    if active != "tab-weather":
        raise PreventUpdate
    horizon = (flt or {}).get("horizon", 16)
    s = rule_engine.summarize_forecast(district, 7)
    if not s:
        return dbc.Alert("No forecast data. Run scripts/run_etl.py", color="danger")
    advs = rule_engine.evaluate(district, crop)
    recent = STORE.get_recent_weather(district, 21)
    fc = STORE.get_forecast(district, horizon)
    series = pd.concat([recent, fc], ignore_index=True)
    fstart = STORE.reference_date + timedelta(days=1)

    kpis = dbc.Row(
        [
            dbc.Col(kpi(t("rain7", lang), f"{num(s['rain_total_mm'], lang)} mm",
                        f"{t('normal', lang)} {num(s.get('normal_rain_mm'), lang)} mm"), md=3, className="mb-3"),
            dbc.Col(kpi(t("tmax", lang), f"{num(s['tmax_max'], lang)}°C",
                        f"{t('normal', lang)} {num(s.get('normal_tmax'), lang)}°C"), md=3, className="mb-3"),
            dbc.Col(kpi(t("tmin", lang), f"{num(s['tmin_min'], lang)}°C",
                        f"{t('normal', lang)} {num(s.get('normal_tmin'), lang)}°C"), md=3, className="mb-3"),
            dbc.Col(kpi(t("soil", lang), num(s.get("soil_moisture_now"), lang, "{:.2f}") + " m³/m³",
                        f"ET0 7d: {num(s['et0_total_mm'], lang)} mm"), md=3, className="mb-3"),
        ]
    )
    ref = STORE.reference_date
    stage = get_stage(crop, ref)
    _hy, start, end, _status = current_or_next_season(crop, ref)
    pills = [
        html.Span(st.label(lang), className="stage-pill" + (" current" if stage and st.key == stage.key else ""))
        for st in CALENDAR[crop]
    ]
    dates = f"{start:%d %b %Y} – {end:%d %b %Y}" if lang == "en" else f"{start:%d-%m-%Y} – {end:%d-%m-%Y}".translate(BN_DIGITS)
    stage_card = card(t("stage", lang), [
        html.Div(f"{crop_label(crop, lang)} · {season_name_for_date(ref, lang)} · {dates}", className="muted mb-2"),
        html.Div(pills, className="stage-strip"),
    ])
    adv_items = [
        html.Div(
            [html.Div([severity_badge(a.severity, lang), html.Span(a.title(lang), className="adv-title")]),
             html.Div(a.message(lang), className="mt-1")],
            className=f"advisory {a.severity}",
        )
        for a in advs
    ]
    title = f"{t('advisories', lang)} — {district_label(district, lang)}, {crop_label(crop, lang)}"
    return html.Div([
        kpis,
        dbc.Row([
            dbc.Col([card(title, adv_items), stage_card], lg=5),
            dbc.Col([
                chart_card(charts.temperature_chart(series, fstart, lang), f"{t('temp_chart', lang)} · {district}"),
                chart_card(charts.rain_chart(series, fstart, lang), f"{t('rain_chart', lang)} · {district}"),
            ], lg=7),
        ]),
    ])
