"""Crop & Weather Advisor — Dash app entry point.

Run:  python app.py      then open http://127.0.0.1:8050
"""

from __future__ import annotations

from datetime import timedelta

import dash
import dash_bootstrap_components as dbc
import pandas as pd
from dash import ALL, Input, Output, State, ctx, dcc, html, no_update
from dash.exceptions import PreventUpdate

from backend import ai_pipeline, charts, exporters, rule_engine, tools, yield_model
from backend.config import SETTINGS
from backend.crop_calendar import (
    CALENDAR,
    current_or_next_season,
    get_stage,
    season_name_for_date,
)
from backend.data_store import STORE
from backend.districts import (
    BN_DIGITS,
    CROPS,
    DISTRICT_BY_NAME,
    DISTRICTS,
    DIVISIONS,
    crop_label,
    district_label,
    division_label,
    resolve_district,
)
from backend.llm_client import CLIENT
from backend.sample_data import COMMODITY_OF_CROP

# ----------------------------------------------------------------------------- startup
STORE.ensure_loaded()
yield_model.load_bundle()


def _auto_refresh_if_stale() -> None:
    """When real weather is more than a day old (e.g. a sleeping server just woke up), refresh the
    recent days + 16-day forecast in a background thread. Demo data is never touched."""
    if not SETTINGS.auto_refresh or "weather" in STORE.synthetic_parts():
        return
    from datetime import datetime
    from zoneinfo import ZoneInfo

    today = datetime.now(ZoneInfo("Asia/Dhaka")).date()
    if (today - STORE.reference_date).days < 1:
        return
    import threading

    from backend.etl import nightly_job

    print(
        f"[app] Weather data ends {STORE.reference_date}; refreshing forecast in the background ..."
    )
    threading.Thread(target=nightly_job, daemon=True, name="weather-refresh").start()


_auto_refresh_if_stale()

DEFAULT_DISTRICT = resolve_district(SETTINGS.default_district) or "Bogura"
DEFAULT_CROP = SETTINGS.default_crop if SETTINGS.default_crop in CROPS else "boro"
DEFAULT_LANG = (
    SETTINGS.default_language if SETTINGS.default_language in ("bn", "en") else "bn"
)

# ----------------------------------------------------------------------------- i18n
TXT = {
    "weather": ("আবহাওয়া", "Weather"),
    "map": ("ফসলের মানচিত্র", "Crop map"),
    "prices": ("বাজারদর", "Prices"),
    "risk": ("ফলনের ঝুঁকি", "Yield risk"),
    "ai": ("এআই পরামর্শক", "AI advisor"),
    "district": ("জেলা", "District"),
    "crop": ("ফসল", "Crop"),
    "language": ("ভাষা", "Language"),
    "filters": ("ফিল্টার", "Filters"),
    "rain7": ("আগামী ৭ দিনের বৃষ্টি", "Rain, next 7 days"),
    "tmax": ("সর্বোচ্চ তাপমাত্রা", "Highest temperature"),
    "tmin": ("সর্বনিম্ন তাপমাত্রা", "Lowest temperature"),
    "soil": ("মাটির আর্দ্রতা (আনুমানিক)", "Soil moisture (est.)"),
    "normal": ("স্বাভাবিক", "normal"),
    "advisories": ("কৃষি সতর্কতা ও করণীয়", "Advisories"),
    "temp_chart": (
        "তাপমাত্রা: গত ২১ দিন ও পূর্বাভাস",
        "Temperature: last 21 days and forecast",
    ),
    "rain_chart": (
        "দৈনিক বৃষ্টি: গত ২১ দিন ও পূর্বাভাস",
        "Daily rain: last 21 days and forecast",
    ),
    "stage": ("ফসলের পর্যায়", "Crop stage"),
    "ask": ("জিজ্ঞাসা করুন", "Ask"),
    "ask_ph": (
        "আপনার প্রশ্ন লিখুন (বাংলা বা ইংরেজি)...",
        "Type your question (Bangla or English)...",
    ),
    "presets": ("দ্রুত পরামর্শ", "Quick advice"),
    "examples": ("উদাহরণ প্রশ্ন", "Example questions"),
    "history": ("সাম্প্রতিক উত্তর", "Recent answers"),
    "thinking": ("এআই ভাবছে", "Thinking"),
    "export_pdf": ("PDF ডাউনলোড", "Download PDF"),
    "export_word": ("Word ডাউনলোড", "Download Word"),
    "high": ("উচ্চ", "High"),
    "medium": ("মাঝারি", "Medium"),
    "info": ("তথ্য", "Info"),
    "demo": (
        "ডেমো ডেটা দেখানো হচ্ছে। আসল আবহাওয়ার জন্য চালান: python scripts/run_etl.py",
        "Showing demo (synthetic) data. For real weather run: python scripts/run_etl.py",
    ),
}


def t(key: str, lang: str) -> str:
    bn, en = TXT[key]
    return bn if lang == "bn" else en


def num(v, lang: str, fmt: str = "{:,.1f}") -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "–"
    s = fmt.format(v)
    return s.translate(BN_DIGITS) if lang == "bn" else s


# ----------------------------------------------------------------------------- layout helpers
def kpi(label: str, value: str, sub: str = "") -> dbc.Card:
    return dbc.Card(
        [
            html.Div(label, className="kpi-label"),
            html.Div(value, className="kpi-value"),
            html.Div(sub, className="kpi-sub"),
        ],
        className="kpi h-100",
    )


def card(title, body, header_right=None) -> dbc.Card:
    header = (
        html.Div(
            [html.Span(title), header_right],
            className="d-flex justify-content-between align-items-center",
        )
        if header_right
        else title
    )
    return dbc.Card([dbc.CardHeader(header), dbc.CardBody(body)], className="mb-3")


def severity_badge(sev: str, lang: str):
    icon = {
        "high": "bi-exclamation-octagon",
        "medium": "bi-exclamation-triangle",
        "info": "bi-info-circle",
    }[sev]
    return html.Span(
        [html.I(className=f"bi {icon} me-1"), t(sev, lang)],
        className=f"sev-badge sev-{sev}",
    )


district_options = [
    {"label": f"{d['name']} · {d['name_bn']}", "value": d["name"]} for d in DISTRICTS
]
crop_options = [
    {"label": f"{m['name']} · {m['name_bn']}", "value": k} for k, m in CROPS.items()
]
y0, y1 = STORE.yield_years()

navbar = html.Div(
    dbc.Row(
        [
            dbc.Col(
                [
                    html.Div("Crop & Weather Advisor", className="brand-title"),
                    html.Div(
                        "কৃষি ও আবহাওয়া পরামর্শক · বাংলাদেশ", className="brand-sub"
                    ),
                ],
                md=3,
            ),
            dbc.Col(
                [
                    html.Div(id="nav-label-district", className="nav-label"),
                    dcc.Dropdown(
                        district_options,
                        DEFAULT_DISTRICT,
                        id="dd-district",
                        clearable=False,
                    ),
                ],
                md=2,
            ),
            dbc.Col(
                [
                    html.Div(id="nav-label-crop", className="nav-label"),
                    dcc.Dropdown(
                        crop_options, DEFAULT_CROP, id="dd-crop", clearable=False
                    ),
                ],
                md=2,
            ),
            dbc.Col(
                [
                    html.Div(id="nav-label-lang", className="nav-label"),
                    dbc.RadioItems(
                        id="radio-lang",
                        options=[
                            {"label": "বাংলা", "value": "bn"},
                            {"label": "English", "value": "en"},
                        ],
                        value=DEFAULT_LANG,
                        inline=True,
                    ),
                ],
                md=2,
            ),
            dbc.Col(
                [
                    dbc.Button(
                        [
                            html.I(className="bi bi-funnel me-1"),
                            html.Span(id="btn-filters-label"),
                        ],
                        id="btn-filters",
                        color="secondary",
                        outline=True,
                        size="sm",
                        className="me-2",
                    ),
                    html.Div(id="nav-status", className="mt-1"),
                ],
                md=3,
                className="text-md-end",
            ),
        ],
        align="center",
        className="g-2",
    ),
    className="app-navbar",
)

filters_offcanvas = dbc.Offcanvas(
    [
        html.Div("Division filter (maps & rankings)", className="section-title"),
        dcc.Dropdown(
            [
                {"label": f"{d} · {division_label(d, 'bn')}", "value": d}
                for d in DIVISIONS
            ],
            [],
            id="flt-divisions",
            multi=True,
            placeholder="All divisions",
        ),
        html.Hr(),
        html.Div("Price markets (up to 4)", className="section-title"),
        dcc.Dropdown(
            [{"label": m, "value": m} for m in STORE.price_markets()],
            ["National average"],
            id="flt-markets",
            multi=True,
        ),
        html.Hr(),
        html.Div("Forecast horizon (weather tab)", className="section-title"),
        dbc.RadioItems(
            id="flt-horizon",
            options=[
                {"label": "7 days", "value": 7},
                {"label": "16 days", "value": 16},
            ],
            value=16,
            inline=True,
        ),
        html.Hr(),
        html.Div("Yield year (crop map)", className="section-title"),
        dcc.Slider(
            y0,
            y1,
            1,
            value=y1,
            id="flt-year",
            marks={y: str(y) for y in range(y0, y1 + 1, 2)},
            tooltip={"placement": "bottom"},
        ),
        html.Hr(),
        dbc.Button("Apply", id="btn-apply", color="success", className="w-100"),
        html.Div(id="filter-note", className="muted mt-2"),
    ],
    id="offcanvas",
    title="Filters",
    placement="end",
    is_open=False,
)

ai_tab = html.Div(
    [
        dbc.Row(
            [
                dbc.Col(
                    [
                        html.Div(id="ai-presets-title", className="section-title"),
                        html.Div(id="ai-presets", className="ai-panel mb-2"),
                        dbc.Textarea(id="ai-question", rows=3, className="mb-2"),
                        dbc.Button(
                            id="ai-ask",
                            color="primary",
                            className="me-2",
                            style={"background": "#534ab7", "borderColor": "#534ab7"},
                        ),
                        html.Span(
                            id="ai-thinking",
                            className="thinking ms-2",
                            style={"display": "none"},
                        ),
                        html.Div(
                            id="ai-examples-title", className="section-title mt-3"
                        ),
                        html.Div(id="ai-examples"),
                        html.Hr(),
                        dcc.Loading(
                            html.Div(
                                [
                                    dcc.Markdown(
                                        id="ai-response",
                                        className="ai-response",
                                        link_target="_blank",
                                    ),
                                    html.Div(id="ai-meta", className="ai-meta"),
                                ]
                            ),
                            type="dot",
                            color="#534ab7",
                        ),
                        html.Div(
                            [
                                dbc.Button(
                                    id="btn-pdf",
                                    color="secondary",
                                    outline=True,
                                    size="sm",
                                    className="me-2 mt-2",
                                ),
                                dbc.Button(
                                    id="btn-word",
                                    color="secondary",
                                    outline=True,
                                    size="sm",
                                    className="mt-2",
                                ),
                            ]
                        ),
                    ],
                    lg=8,
                ),
                dbc.Col(
                    [
                        html.Div(id="ai-history-title", className="section-title"),
                        html.Div(id="ai-history"),
                        html.Hr(),
                        html.Div(id="ai-model-info", className="muted"),
                    ],
                    lg=4,
                ),
            ]
        )
    ],
    className="pt-3",
)

app = dash.Dash(
    __name__,
    # Bootstrap + icons are bundled in assets/ so the app works offline
    external_stylesheets=[],
    title="Crop & Weather Advisor",
    suppress_callback_exceptions=True,
)
server = app.server

app.layout = html.Div(
    [
        dcc.Store(
            id="store-filters",
            data={
                "divisions": [],
                "markets": ["National average"],
                "horizon": 16,
                "year": y1,
            },
        ),
        dcc.Store(id="store-ai-history", storage_type="session", data=[]),
        dcc.Store(id="store-last-response", data=None),
        dcc.Download(id="download"),
        navbar,
        filters_offcanvas,
        dbc.Container(
            [
                html.Div(id="demo-banner"),
                dbc.Tabs(
                    [
                        dbc.Tab(
                            tab_id="tab-weather",
                            id="tab-weather-label",
                            children=html.Div(id="tab-weather", className="pt-3"),
                        ),
                        dbc.Tab(
                            tab_id="tab-map",
                            id="tab-map-label",
                            children=html.Div(
                                [
                                    dbc.Row(
                                        [
                                            dbc.Col(
                                                dbc.RadioItems(
                                                    id="map-metric",
                                                    options=[
                                                        {
                                                            "label": "Yield (t/ha)",
                                                            "value": "yield_t_ha",
                                                        },
                                                        {
                                                            "label": "Production (t)",
                                                            "value": "production_t",
                                                        },
                                                        {
                                                            "label": "Area (ha)",
                                                            "value": "area_ha",
                                                        },
                                                    ],
                                                    value="yield_t_ha",
                                                    inline=True,
                                                ),
                                                md=8,
                                            ),
                                            dbc.Col(
                                                dbc.Button(
                                                    [
                                                        html.I(
                                                            className="bi bi-download me-1"
                                                        ),
                                                        "CSV",
                                                    ],
                                                    id="btn-csv-yields",
                                                    size="sm",
                                                    color="secondary",
                                                    outline=True,
                                                ),
                                                md=4,
                                                className="text-end",
                                            ),
                                        ],
                                        className="pt-3 pb-2",
                                    ),
                                    html.Div(id="tab-map"),
                                ]
                            ),
                        ),
                        dbc.Tab(
                            tab_id="tab-prices",
                            id="tab-prices-label",
                            children=html.Div(id="tab-prices", className="pt-3"),
                        ),
                        dbc.Tab(
                            tab_id="tab-risk",
                            id="tab-risk-label",
                            children=html.Div(
                                [
                                    html.Div(
                                        dbc.Button(
                                            [
                                                html.I(className="bi bi-download me-1"),
                                                "CSV",
                                            ],
                                            id="btn-csv-risk",
                                            size="sm",
                                            color="secondary",
                                            outline=True,
                                        ),
                                        className="text-end pt-3",
                                    ),
                                    html.Div(id="tab-risk"),
                                ]
                            ),
                        ),
                        dbc.Tab(tab_id="tab-ai", id="tab-ai-label", children=ai_tab),
                    ],
                    id="tabs",
                    active_tab="tab-weather",
                    className="mt-3",
                ),
                html.Div(
                    [
                        "Developed by ",
                        html.A(
                            "Saimim",
                            href="https://github.com/saimim",
                            target="_blank",
                            style={
                                "color": "inherit",
                                "textDecoration": "none",
                                "fontWeight": 600,
                            },
                        ),
                        " and ",
                        html.A(
                            "Sayone",
                            href="https://github.com/Sayone08",
                            target="_blank",
                            style={
                                "color": "inherit",
                                "textDecoration": "none",
                                "fontWeight": 600,
                            },
                        ),
                    ],
                    style={
                        "textAlign": "center",
                        "color": "#6c757d",
                        "fontSize": "0.85rem",
                        "marginBottom": "1.5rem",
                    },
                ),
            ],
            fluid=True,
            className="px-lg-4",
        ),
    ]
)


# ----------------------------------------------------------------------------- navbar / labels
@app.callback(
    Output("nav-label-district", "children"),
    Output("nav-label-crop", "children"),
    Output("nav-label-lang", "children"),
    Output("btn-filters-label", "children"),
    Output("tab-weather-label", "label"),
    Output("tab-map-label", "label"),
    Output("tab-prices-label", "label"),
    Output("tab-risk-label", "label"),
    Output("tab-ai-label", "label"),
    Output("nav-status", "children"),
    Output("demo-banner", "children"),
    Input("radio-lang", "value"),
)
def update_labels(lang):
    ok, reason = CLIENT.is_configured()
    ai_badge = dbc.Badge(
        [html.I(className="bi bi-stars me-1"), CLIENT.describe()],
        color="light",
        text_color="dark" if not ok else "primary",
        className="data-badge me-1 border",
        title=reason,
    )
    parts = STORE.synthetic_parts()
    if len(parts) == 3:
        badge_text = "Demo data"
    elif parts:
        badge_text = f"Live weather to {STORE.reference_date} · demo {', '.join(parts)}"
    else:
        badge_text = f"Live data to {STORE.reference_date}"
    data_badge = dbc.Badge(
        badge_text,
        color="warning" if parts else "success",
        className="data-badge",
        text_color="dark" if parts else None,
    )
    if "weather" in parts:
        banner = dbc.Alert(
            t("demo", lang), color="warning", className="mt-3 mb-0 py-2 small"
        )
    elif parts:
        names_bn = {"yields": "ফলন", "prices": "বাজারদর"}
        msg = (
            f"আবহাওয়া আসল (Open-Meteo)। ডেমো ডেটা: {', '.join(names_bn[p] for p in parts)} — আসল তথ্যের জন্য data/raw/ এ CSV যোগ করুন।"
            if lang == "bn"
            else f"Weather is live (Open-Meteo). Still demo data: {', '.join(parts)} — add CSVs in data/raw/ (see docs/DATA_SOURCES.md)."
        )
        banner = dbc.Alert(msg, color="info", className="mt-3 mb-0 py-2 small")
    else:
        banner = None
    return (
        t("district", lang),
        t("crop", lang),
        t("language", lang),
        t("filters", lang),
        t("weather", lang),
        t("map", lang),
        t("prices", lang),
        t("risk", lang),
        t("ai", lang),
        None,
        None,
    )


@app.callback(
    Output("offcanvas", "is_open"),
    Input("btn-filters", "n_clicks"),
    State("offcanvas", "is_open"),
    prevent_initial_call=True,
)
def toggle_filters(_n, is_open):
    return not is_open


@app.callback(
    Output("store-filters", "data"),
    Output("filter-note", "children"),
    Input("btn-apply", "n_clicks"),
    State("flt-divisions", "value"),
    State("flt-markets", "value"),
    State("flt-horizon", "value"),
    State("flt-year", "value"),
    prevent_initial_call=True,
)
def apply_filters(_n, divisions, markets, horizon, year):
    markets = (markets or ["National average"])[:4]
    return {
        "divisions": divisions or [],
        "markets": markets,
        "horizon": horizon,
        "year": year,
    }, "Filters applied ✓"


# ----------------------------------------------------------------------------- weather tab
@app.callback(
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

    rain_delta = ""
    if s.get("normal_rain_mm") is not None:
        rain_delta = f"{t('normal', lang)} {num(s['normal_rain_mm'], lang)} mm"
    kpis = dbc.Row(
        [
            dbc.Col(
                kpi(
                    t("rain7", lang), f"{num(s['rain_total_mm'], lang)} mm", rain_delta
                ),
                md=3,
                className="mb-3",
            ),
            dbc.Col(
                kpi(
                    t("tmax", lang),
                    f"{num(s['tmax_max'], lang)}°C",
                    f"{t('normal', lang)} {num(s.get('normal_tmax'), lang)}°C",
                ),
                md=3,
                className="mb-3",
            ),
            dbc.Col(
                kpi(
                    t("tmin", lang),
                    f"{num(s['tmin_min'], lang)}°C",
                    f"{t('normal', lang)} {num(s.get('normal_tmin'), lang)}°C",
                ),
                md=3,
                className="mb-3",
            ),
            dbc.Col(
                kpi(
                    t("soil", lang),
                    num(s.get("soil_moisture_now"), lang, "{:.2f}") + " m³/m³",
                    f"ET0 7d: {num(s['et0_total_mm'], lang)} mm",
                ),
                md=3,
                className="mb-3",
            ),
        ]
    )

    # crop stage strip
    ref = STORE.reference_date
    stage = get_stage(crop, ref)
    hy, start, end, status = current_or_next_season(crop, ref)
    pills = [
        html.Span(
            st.label(lang),
            className="stage-pill"
            + (" current" if stage and st.key == stage.key else ""),
        )
        for st in CALENDAR[crop]
    ]
    season_line = f"{crop_label(crop, lang)} · {season_name_for_date(ref, lang)} · " + (
        f"{start:%d %b %Y} – {end:%d %b %Y}"
        if lang == "en"
        else f"{start:%d-%m-%Y} – {end:%d-%m-%Y}".translate(BN_DIGITS)
    )
    stage_card = card(
        t("stage", lang),
        [
            html.Div(season_line, className="muted mb-2"),
            html.Div(pills, className="stage-strip"),
        ],
    )

    adv_items = [
        html.Div(
            [
                html.Div(
                    [
                        severity_badge(a.severity, lang),
                        html.Span(a.title(lang), className="adv-title"),
                    ]
                ),
                html.Div(a.message(lang), className="mt-1"),
            ],
            className=f"advisory {a.severity}",
        )
        for a in advs
    ]
    title = f"{t('advisories', lang)} — {district_label(district, lang)}, {crop_label(crop, lang)}"
    return html.Div(
        [
            kpis,
            dbc.Row(
                [
                    dbc.Col([card(title, adv_items), stage_card], lg=5),
                    dbc.Col(
                        [
                            card(
                                t("temp_chart", lang),
                                dcc.Graph(
                                    figure=charts.temperature_chart(
                                        series, fstart, lang
                                    ),
                                    config={"displayModeBar": False},
                                ),
                            ),
                            card(
                                t("rain_chart", lang),
                                dcc.Graph(
                                    figure=charts.rain_chart(series, fstart, lang),
                                    config={"displayModeBar": False},
                                ),
                            ),
                        ],
                        lg=7,
                    ),
                ]
            ),
        ]
    )


# ----------------------------------------------------------------------------- crop map tab
@app.callback(
    Output("tab-map", "children"),
    Input("tabs", "active_tab"),
    Input("dd-district", "value"),
    Input("dd-crop", "value"),
    Input("radio-lang", "value"),
    Input("map-metric", "value"),
    Input("store-filters", "data"),
)
def render_map(active, district, crop, lang, metric, flt):
    if active != "tab-map":
        raise PreventUpdate
    flt = flt or {}
    year = flt.get("year", y1)
    df = STORE.get_yields(
        crop, divisions=flt.get("divisions") or None, year_range=(year, year)
    )
    units = {"yield_t_ha": "t/ha", "production_t": "t", "area_ha": "ha"}
    if df.empty:
        return dbc.Alert(f"No {crop} data for {year}", color="secondary")
    df["lat"] = df["district"].map(lambda d: DISTRICT_BY_NAME[d]["lat"])
    df["lon"] = df["district"].map(lambda d: DISTRICT_BY_NAME[d]["lon"])
    df["name_bn"] = df["district"].map(lambda d: DISTRICT_BY_NAME[d]["name_bn"])
    df["yield_t_ha"] = df["yield_t_ha"].round(2)
    fig_map = charts.district_map(
        df,
        metric,
        units[metric],
        hover_cols=["name_bn", "yield_t_ha", "production_t", "area_ha"],
    )
    hist = STORE.get_yields(crop, district)
    nat = STORE.get_yields(crop)
    top = charts.ranked_bar(df, "district", metric, units[metric])
    total_prod = df["production_t"].sum()
    head = dbc.Row(
        [
            dbc.Col(
                kpi(
                    f"{crop_label(crop, lang)} · {year}",
                    f"{num(df['yield_t_ha'].mean(), lang, '{:.2f}')} t/ha",
                    "Mean district yield",
                ),
                md=4,
                className="mb-3",
            ),
            dbc.Col(
                kpi(
                    "Total production",
                    f"{num(total_prod / 1e6, lang, '{:.2f}')} Mt",
                    f"{len(df)} districts",
                ),
                md=4,
                className="mb-3",
            ),
            dbc.Col(
                kpi(
                    district_label(district, lang),
                    f"{num(hist[hist['year'] == year]['yield_t_ha'].mean(), lang, '{:.2f}')} t/ha",
                    f"National avg {num(nat[nat['year'] == year]['yield_t_ha'].mean(), lang, '{:.2f}')} t/ha",
                ),
                md=4,
                className="mb-3",
            ),
        ]
    )
    geo_note = (
        ""
        if SETTINGS.geojson_path.exists()
        else " (points at district HQs — add a GeoJSON for filled districts, see docs/DATA_SOURCES.md)"
    )
    return html.Div(
        [
            head,
            dbc.Row(
                [
                    dbc.Col(
                        card(
                            f"Map: {units[metric]}{geo_note}",
                            dcc.Graph(figure=fig_map, config={"displayModeBar": False}),
                        ),
                        lg=7,
                    ),
                    dbc.Col(
                        [
                            card(
                                f"Top districts · {units[metric]}",
                                dcc.Graph(figure=top, config={"displayModeBar": False}),
                            ),
                            card(
                                f"{district_label(district, lang)}: yield history",
                                dcc.Graph(
                                    figure=charts.yield_trend_chart(hist),
                                    config={"displayModeBar": False},
                                ),
                            ),
                        ],
                        lg=5,
                    ),
                ]
            ),
        ]
    )


@app.callback(
    Output("download", "data", allow_duplicate=True),
    Input("btn-csv-yields", "n_clicks"),
    State("dd-crop", "value"),
    prevent_initial_call=True,
)
def download_yields(_n, crop):
    df = STORE.get_yields(crop)
    return dcc.send_data_frame(df.to_csv, f"yields_{crop}.csv", index=False)


# ----------------------------------------------------------------------------- prices tab
@app.callback(
    Output("tab-prices", "children"),
    Input("tabs", "active_tab"),
    Input("dd-crop", "value"),
    Input("radio-lang", "value"),
    Input("store-filters", "data"),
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

    kpis = dbc.Row(
        [
            dbc.Col(
                kpi(
                    f"{CROPS[crop]['price_label']} · {info['market']}",
                    f"Tk {num(info['price_tk_kg'], lang, '{:.2f}')}/kg",
                    info["date"],
                ),
                md=3,
                className="mb-3",
            ),
            dbc.Col(
                kpi("7-day change", pct(info["change_7d_pct"])), md=3, className="mb-3"
            ),
            dbc.Col(
                kpi("30-day change", pct(info["change_30d_pct"])),
                md=3,
                className="mb-3",
            ),
            dbc.Col(
                kpi("1-year change", pct(info["change_365d_pct"])),
                md=3,
                className="mb-3",
            ),
        ]
    )
    return html.Div(
        [
            kpis,
            dbc.Row(
                [
                    dbc.Col(
                        card(
                            f"{commodity.title()} price, last 2 years (Tk/kg)",
                            dcc.Graph(
                                figure=charts.price_chart(df, markets),
                                config={"displayModeBar": False},
                            ),
                        ),
                        lg=8,
                    ),
                    dbc.Col(
                        card(
                            "Seasonal pattern (all years)",
                            [
                                dcc.Graph(
                                    figure=charts.seasonal_chart(hist, lang),
                                    config={"displayModeBar": False},
                                ),
                                html.Div(
                                    "Above 1 = month is usually more expensive than the yearly average.",
                                    className="muted",
                                ),
                            ],
                        ),
                        lg=4,
                    ),
                ]
            ),
        ]
    )


# ----------------------------------------------------------------------------- yield risk tab
@app.callback(
    Output("tab-risk", "children"),
    Input("tabs", "active_tab"),
    Input("dd-district", "value"),
    Input("dd-crop", "value"),
    Input("radio-lang", "value"),
    Input("store-filters", "data"),
)
def render_risk(active, district, crop, lang, flt):
    if active != "tab-risk":
        raise PreventUpdate
    preds, info = yield_model.predict_current(crop)
    if preds.empty:
        return dbc.Alert(
            info.get("error", "No prediction available"), color="secondary"
        )
    divisions = (flt or {}).get("divisions") or []
    view = preds[preds["division"].isin(divisions)] if divisions else preds
    m = info.get("metrics", {})
    status_txt = {
        "in_season": "in season (to date + forecast + analog years)",
        "upcoming": "not started (analog years only)",
    }.get(info["status"], info["status"])
    my = preds[preds["district"] == district]
    my_card = None
    if not my.empty:
        r = my.iloc[0]
        drivers = ", ".join(
            f"{yield_model.FEATURE_LABELS.get(d['feature'], (d['feature'], d['feature']))[1 if lang == 'bn' else 0]} "
            f"{num(d['value'], lang)} (normal {num(d['normal'], lang)})"
            for d in r["drivers"]
        )
        my_card = kpi(
            f"{district_label(district, lang)} · {crop_label(crop, lang)} {info['harvest_year']}",
            f"{num(r['predicted'], lang, '{:.2f}')} t/ha ({num(r['change_pct'], lang, '{:+.1f}')}%)",
            f"Range {num(r['low'], lang, '{:.2f}')}–{num(r['high'], lang, '{:.2f}')} · 5-yr avg {num(r['avg_5yr'], lang, '{:.2f}')} · Risk {r['risk']} · Drivers: {drivers}",
        )
    counts = view["risk"].value_counts()
    head = dbc.Row(
        [
            dbc.Col(my_card, lg=6, className="mb-3"),
            dbc.Col(
                kpi(
                    "Districts at risk",
                    f"{counts.get('High', 0)} high · {counts.get('Moderate', 0)} moderate",
                    f"Season {info['start']} → {info['end']} · {status_txt}",
                ),
                lg=3,
                className="mb-3",
            ),
            dbc.Col(
                kpi(
                    "Model accuracy (holdout)",
                    f"±{m.get('mae_t_ha', '–')} t/ha",
                    f"R² {m.get('r2', '–')} · naive baseline ±{m.get('mae_baseline_t_ha', '–')} · test {m.get('test_years')}",
                ),
                lg=3,
                className="mb-3",
            ),
        ]
    )
    map_df = view.copy()
    map_df["risk"] = pd.Categorical(
        map_df["risk"], categories=["High", "Moderate", "Low"]
    )
    fig_map = charts.district_map(
        map_df.astype({"risk": str}),
        "risk",
        "Risk",
        hover_cols=["predicted", "avg_5yr", "change_pct"],
        discrete_colors=charts.RISK_COLOR,
    )
    table = view[
        [
            "district",
            "division",
            "predicted",
            "low",
            "high",
            "avg_5yr",
            "change_pct",
            "risk",
        ]
    ].rename(
        columns={
            "predicted": "Predicted t/ha",
            "low": "Low",
            "high": "High",
            "avg_5yr": "5-yr avg",
            "change_pct": "Change %",
            "risk": "Risk",
        }
    )
    return html.Div(
        [
            head,
            dbc.Row(
                [
                    dbc.Col(
                        card(
                            "Risk map (status colours + labels in hover/legend)",
                            dcc.Graph(figure=fig_map, config={"displayModeBar": False}),
                        ),
                        lg=6,
                    ),
                    dbc.Col(
                        [
                            card(
                                "Most affected districts (% vs 5-year average)",
                                dcc.Graph(
                                    figure=charts.change_bar(view),
                                    config={"displayModeBar": False},
                                ),
                            ),
                            card(
                                "What drives the model",
                                dcc.Graph(
                                    figure=charts.importance_chart(
                                        info.get("importance", []),
                                        yield_model.FEATURE_LABELS,
                                        lang,
                                    ),
                                    config={"displayModeBar": False},
                                ),
                            ),
                        ],
                        lg=6,
                    ),
                ]
            ),
            card(
                "All districts",
                html.Div(
                    dbc.Table.from_dataframe(
                        table, striped=True, hover=True, size="sm"
                    ),
                    style={"maxHeight": "420px", "overflowY": "auto"},
                ),
            ),
        ]
    )


@app.callback(
    Output("download", "data", allow_duplicate=True),
    Input("btn-csv-risk", "n_clicks"),
    State("dd-crop", "value"),
    prevent_initial_call=True,
)
def download_risk(_n, crop):
    preds, _ = yield_model.predict_current(crop)
    return dcc.send_data_frame(
        preds.drop(columns=["drivers"]).to_csv, f"yield_risk_{crop}.csv", index=False
    )


# ----------------------------------------------------------------------------- AI tab
@app.callback(
    Output("ai-presets-title", "children"),
    Output("ai-presets", "children"),
    Output("ai-examples-title", "children"),
    Output("ai-examples", "children"),
    Output("ai-question", "placeholder"),
    Output("ai-ask", "children"),
    Output("btn-pdf", "children"),
    Output("btn-word", "children"),
    Output("ai-history-title", "children"),
    Output("ai-model-info", "children"),
    Input("radio-lang", "value"),
)
def ai_static(lang):
    presets = [
        dbc.Button(
            spec["label_bn"] if lang == "bn" else spec["label_en"],
            id={"type": "preset", "key": key},
            color="light",
            className="preset-btn border",
        )
        for key, spec in ai_pipeline.PRESETS.items()
    ]
    examples = [
        dbc.Badge(
            q,
            id={"type": "example", "idx": i},
            color="light",
            text_color="dark",
            className="example-chip border",
        )
        for i, q in enumerate(ai_pipeline.EXAMPLE_QUESTIONS[lang])
    ]
    ok, reason = CLIENT.is_configured()
    model_info = [
        html.Div([html.I(className="bi bi-cpu me-1"), CLIENT.describe()]),
        html.Div(
            (
                reason
                if not ok
                else "Router → tools → advisor. Numbers come only from the app's data."
            ),
            className="mt-1",
        ),
    ]
    return (
        t("presets", lang),
        presets,
        t("examples", lang),
        examples,
        t("ask_ph", lang),
        [html.I(className="bi bi-send me-1"), t("ask", lang)],
        [html.I(className="bi bi-file-earmark-pdf me-1"), t("export_pdf", lang)],
        [html.I(className="bi bi-file-earmark-word me-1"), t("export_word", lang)],
        t("history", lang),
        model_info,
    )


@app.callback(
    Output("ai-question", "value"),
    Input({"type": "example", "idx": ALL}, "n_clicks"),
    State("radio-lang", "value"),
    prevent_initial_call=True,
)
def fill_example(clicks, lang):
    if not ctx.triggered_id or not any(clicks):
        raise PreventUpdate
    return ai_pipeline.EXAMPLE_QUESTIONS[lang][ctx.triggered_id["idx"]]


# Thinking indicator: shown instantly in the browser, hidden when the server answers
app.clientside_callback(
    """
    function(askClicks, presetClicks, lang) {
        const clicked = (askClicks || 0) > 0 || (presetClicks || []).some(c => (c || 0) > 0);
        if (!clicked) { return [window.dash_clientside.no_update, window.dash_clientside.no_update]; }
        const label = lang === 'bn' ? 'এআই ভাবছে' : 'Thinking';
        return [{'display': 'inline'}, [label + ' ', '●', '●', '●'].map((c, i) => i === 0 ? c : {'type': 'Span', 'namespace': 'dash_html_components', 'props': {'children': c, 'className': 'dot'}})];
    }
    """,
    Output("ai-thinking", "style"),
    Output("ai-thinking", "children"),
    Input("ai-ask", "n_clicks"),
    Input({"type": "preset", "key": ALL}, "n_clicks"),
    State("radio-lang", "value"),
    prevent_initial_call=True,
)


def _meta_line(resp: dict, lang: str) -> str:
    mode = (
        "AI"
        if resp["mode"] == "llm"
        else ("নিয়মভিত্তিক" if lang == "bn" else "Rule-based")
    )
    parts = [mode]
    if resp.get("model"):
        parts.append(resp["model"])
    if resp.get("tools_used"):
        parts.append("tools: " + ", ".join(dict.fromkeys(resp["tools_used"])))
    if resp.get("timings"):
        parts.append(
            " · ".join(
                f"{k.replace('_s', '')} {v}s" for k, v in resp["timings"].items()
            )
        )
    line = " · ".join(parts)
    if resp.get("notice"):
        line += f"  ⚠ {resp['notice']}"
    return line


@app.callback(
    Output("ai-response", "children"),
    Output("ai-meta", "children"),
    Output("store-last-response", "data"),
    Output("store-ai-history", "data"),
    Output("ai-thinking", "style", allow_duplicate=True),
    Input("ai-ask", "n_clicks"),
    Input({"type": "preset", "key": ALL}, "n_clicks"),
    State("ai-question", "value"),
    State("dd-district", "value"),
    State("dd-crop", "value"),
    State("radio-lang", "value"),
    State("store-ai-history", "data"),
    prevent_initial_call=True,
)
def run_ai(ask_clicks, preset_clicks, question, district, crop, lang, history):
    trig = ctx.triggered_id
    if trig is None:
        raise PreventUpdate
    hidden = {"display": "none"}
    if isinstance(trig, dict) and trig.get("type") == "preset":
        if not any(preset_clicks):
            raise PreventUpdate
        resp = ai_pipeline.run_preset(trig["key"], district, crop, lang)
    else:
        if not question or not question.strip():
            msg = (
                "অনুগ্রহ করে একটি প্রশ্ন লিখুন।"
                if lang == "bn"
                else "Please type a question first."
            )
            return msg, "", no_update, no_update, hidden
        resp = ai_pipeline.run_question(question, district, crop, lang, history=history)
    data = resp.to_dict()
    history = ([data] + (history or []))[:10]
    return resp.markdown, _meta_line(data, lang), data, history, hidden


@app.callback(
    Output("ai-history", "children"),
    Input("store-ai-history", "data"),
    Input("radio-lang", "value"),
)
def render_history(history, lang):
    if not history:
        return html.Div("—", className="muted")
    items = []
    for i, h in enumerate(history):
        label = h.get("question", "")[:70] + (
            "…" if len(h.get("question", "")) > 70 else ""
        )
        items.append(
            html.Div(
                [
                    html.Div(label),
                    html.Div(
                        f"{h.get('created_at', '')} · {district_label(h['district'], lang)} · {crop_label(h['crop'], lang)}",
                        className="muted small",
                    ),
                ],
                id={"type": "history", "idx": i},
                className="history-item",
                n_clicks=0,
            )
        )
    return items


@app.callback(
    Output("ai-response", "children", allow_duplicate=True),
    Output("ai-meta", "children", allow_duplicate=True),
    Output("store-last-response", "data", allow_duplicate=True),
    Input({"type": "history", "idx": ALL}, "n_clicks"),
    State("store-ai-history", "data"),
    State("radio-lang", "value"),
    prevent_initial_call=True,
)
def show_history(clicks, history, lang):
    if not ctx.triggered_id or not any(clicks or []):
        raise PreventUpdate
    item = history[ctx.triggered_id["idx"]]
    return item["markdown"], _meta_line(item, lang), item


@app.callback(
    Output("download", "data"),
    Input("btn-pdf", "n_clicks"),
    Input("btn-word", "n_clicks"),
    State("store-last-response", "data"),
    State("radio-lang", "value"),
    prevent_initial_call=True,
)
def export_answer(_pdf, _word, resp, lang):
    if not resp:
        raise PreventUpdate
    title = (
        "কৃষি পরামর্শ — Crop & Weather Advisor"
        if lang == "bn"
        else "Crop & Weather Advisory"
    )
    meta = {
        **resp,
        "district": f"{resp['district']} ({district_label(resp['district'], 'bn')})",
        "crop": f"{crop_label(resp['crop'], 'en')} ({crop_label(resp['crop'], 'bn')})",
    }
    stamp = resp.get("created_at", "").replace(" ", "_").replace(":", "")
    if ctx.triggered_id == "btn-pdf":
        data = exporters.to_pdf(resp["markdown"], title, meta)
        return dcc.send_bytes(data, f"advisory_{resp['district']}_{stamp}.pdf")
    data = exporters.to_docx(resp["markdown"], title, meta)
    return dcc.send_bytes(data, f"advisory_{resp['district']}_{stamp}.docx")


# ----------------------------------------------------------------------------- main
def _start_scheduler() -> None:
    if not SETTINGS.enable_scheduler:
        return
    from apscheduler.schedulers.background import BackgroundScheduler

    from backend.etl import nightly_job

    sched = BackgroundScheduler(timezone="Asia/Dhaka")
    sched.add_job(
        nightly_job,
        "cron",
        hour=SETTINGS.scheduler_hour,
        minute=7,
        id="weather_refresh",
    )
    sched.start()
    print(
        f"[scheduler] Nightly weather refresh at {SETTINGS.scheduler_hour:02d}:07 Asia/Dhaka"
    )


if __name__ == "__main__":
    import os

    # Flask's reloader starts the app twice; only start the scheduler in the serving process
    if not SETTINGS.app_debug or os.environ.get("WERKZEUG_RUN_MAIN") == "true":
        _start_scheduler()
    print(f"[app] LLM: {CLIENT.describe()}")
    print(f"[app] Open http://{SETTINGS.app_host}:{SETTINGS.app_port}")
    app.run(host=SETTINGS.app_host, port=SETTINGS.app_port, debug=SETTINGS.app_debug)
