"""Crop & Weather Advisor — Dash app entry point.

Run:  python app.py      then open http://127.0.0.1:8050

The layout is assembled here; each tab's layout and callbacks live in `ui/` (one module per tab).
Global controls (district, crop, language, and the filter panel: divisions, year range, markets, forecast
horizon) are stored in session-persisted `dcc.Store`s and drive every tab.
"""

from __future__ import annotations

import os

import dash
import dash_bootstrap_components as dbc
from dash import Input, Output, State, dcc, html

from backend import yield_model
from backend.config import SETTINGS
from backend.data_store import STORE
from backend.districts import (
    CROPS,
    DISTRICTS,
    DIVISIONS,
    division_label,
    resolve_district,
)
from backend.llm_client import CLIENT

# ----------------------------------------------------------------------------- startup
STORE.ensure_loaded()
yield_model.load_bundle()

from ui import (
    tab_ai,
    tab_analytics,
    tab_crops,
    tab_data,
    tab_weather,
)  # noqa: E402  (callbacks register on import)
from ui.common import filters_text, t  # noqa: E402

DEFAULT_DISTRICT = resolve_district(SETTINGS.default_district) or "Bogura"
DEFAULT_CROP = SETTINGS.default_crop if SETTINGS.default_crop in CROPS else "boro"
DEFAULT_LANG = (
    SETTINGS.default_language if SETTINGS.default_language in ("bn", "en") else "bn"
)
W_FIRST_YEAR = int(str(STORE.weather["date"][0])[:4])
W_LAST_YEAR = STORE.reference_date.year


def _auto_refresh_if_stale() -> None:
    """When real weather is more than a day old (a sleeping server just woke up), refresh the recent days and
    the 16-day forecast in a background thread. Demo data is never touched."""
    if not SETTINGS.auto_refresh or "weather" in STORE.synthetic_parts():
        return
    from datetime import datetime
    from zoneinfo import ZoneInfo

    if (datetime.now(ZoneInfo("Asia/Dhaka")).date() - STORE.reference_date).days < 1:
        return
    import threading

    from backend.etl import nightly_job

    print(
        f"[app] Weather data ends {STORE.reference_date}; refreshing forecast in the background ..."
    )
    threading.Thread(target=nightly_job, daemon=True, name="weather-refresh").start()


_auto_refresh_if_stale()

# ----------------------------------------------------------------------------- layout
district_options = [
    {"label": f"{d['name']} · {d['name_bn']}", "value": d["name"]} for d in DISTRICTS
]
crop_options = [
    {"label": f"{m['name']} · {m['name_bn']}", "value": k} for k, m in CROPS.items()
]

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
                        persistence=True,
                        persistence_type="session",
                    ),
                ],
                md=2,
            ),
            dbc.Col(
                [
                    html.Div(id="nav-label-crop", className="nav-label"),
                    dcc.Dropdown(
                        crop_options,
                        DEFAULT_CROP,
                        id="dd-crop",
                        clearable=False,
                        persistence=True,
                        persistence_type="session",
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
                        persistence=True,
                        persistence_type="session",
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
                    )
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
        html.Div(
            "Global filters apply to every tab and to the AI assistant.",
            className="muted mb-3",
        ),
        html.Div("Divisions", className="section-title"),
        dcc.Dropdown(
            [
                {"label": f"{d} · {division_label(d, 'bn')}", "value": d}
                for d in DIVISIONS
            ],
            [],
            id="flt-divisions",
            multi=True,
            placeholder="All divisions",
            persistence=True,
            persistence_type="session",
        ),
        html.Hr(),
        html.Div("Year range", className="section-title"),
        dcc.RangeSlider(
            W_FIRST_YEAR,
            W_LAST_YEAR,
            1,
            value=[W_FIRST_YEAR, W_LAST_YEAR],
            id="flt-years",
            marks={y: str(y) for y in range(W_FIRST_YEAR, W_LAST_YEAR + 1)},
            persistence=True,
            persistence_type="session",
        ),
        html.Hr(),
        html.Div("Price markets (up to 4)", className="section-title"),
        dcc.Dropdown(
            [{"label": m, "value": m} for m in STORE.price_markets()],
            ["National average"],
            id="flt-markets",
            multi=True,
            persistence=True,
            persistence_type="session",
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
            persistence=True,
            persistence_type="session",
        ),
        html.Hr(),
        dbc.Button("Apply", id="btn-apply", color="success", className="w-100 mb-2"),
        dbc.Button(
            "Reset filters",
            id="btn-reset-filters",
            color="secondary",
            outline=True,
            className="w-100",
        ),
    ],
    id="offcanvas",
    title="Filters",
    placement="end",
    is_open=False,
)

footer = html.Div(
    [
        "Developed by ",
        html.A(
            "Saimim",
            href="https://github.com/saimim",
            target="_blank",
            style={"color": "inherit", "textDecoration": "none", "fontWeight": 600},
        ),
        " and ",
        html.A(
            "Sayone",
            href="https://github.com/Sayone08",
            target="_blank",
            style={"color": "inherit", "textDecoration": "none", "fontWeight": 600},
        ),
    ],
    style={
        "textAlign": "center",
        "color": "#6c757d",
        "fontSize": "0.85rem",
        "marginBottom": "1.5rem",
    },
)

app = dash.Dash(
    __name__,
    external_stylesheets=[],  # Bootstrap + icons are bundled in assets/ so the app works offline
    title="Crop & Weather Advisor",
    suppress_callback_exceptions=True,
)
server = app.server

app.layout = html.Div(
    [
        dcc.Store(
            id="store-filters",
            storage_type="session",
            data={
                "divisions": [],
                "years": None,
                "markets": ["National average"],
                "horizon": 16,
            },
        ),
        dcc.Store(id="store-ai-history", storage_type="session", data=[]),
        dcc.Store(id="store-last-response", data=None),
        dcc.Download(id="download"),
        navbar,
        filters_offcanvas,
        dbc.Container(
            [
                html.Div(id="active-filters", className="muted mt-2"),
                dbc.Tabs(
                    [
                        dbc.Tab(
                            tab_weather.layout,
                            tab_id="tab-weather",
                            id="tab-weather-label",
                        ),
                        dbc.Tab(
                            tab_analytics.layout,
                            tab_id="tab-analytics",
                            id="tab-analytics-label",
                        ),
                        dbc.Tab(
                            tab_crops.map_layout, tab_id="tab-map", id="tab-map-label"
                        ),
                        dbc.Tab(
                            tab_crops.prices_layout,
                            tab_id="tab-prices",
                            id="tab-prices-label",
                        ),
                        dbc.Tab(
                            tab_crops.risk_layout,
                            tab_id="tab-risk",
                            id="tab-risk-label",
                        ),
                        dbc.Tab(
                            tab_data.layout, tab_id="tab-data", id="tab-data-label"
                        ),
                        dbc.Tab(tab_ai.layout, tab_id="tab-ai", id="tab-ai-label"),
                    ],
                    id="tabs",
                    active_tab="tab-weather",
                    className="mt-2",
                    persistence=True,
                    persistence_type="session",
                ),
                footer,
            ],
            fluid=True,
            className="px-lg-4",
        ),
    ]
)


# ----------------------------------------------------------------------------- global callbacks
@app.callback(
    Output("nav-label-district", "children"),
    Output("nav-label-crop", "children"),
    Output("nav-label-lang", "children"),
    Output("btn-filters-label", "children"),
    Output("tab-weather-label", "label"),
    Output("tab-analytics-label", "label"),
    Output("tab-map-label", "label"),
    Output("tab-prices-label", "label"),
    Output("tab-risk-label", "label"),
    Output("tab-data-label", "label"),
    Output("tab-ai-label", "label"),
    Input("radio-lang", "value"),
)
def update_labels(lang):
    return (
        t("district", lang),
        t("crop", lang),
        t("language", lang),
        t("filters", lang),
        t("weather", lang),
        t("analytics", lang),
        t("map", lang),
        t("prices", lang),
        t("risk", lang),
        t("data", lang),
        t("ai", lang),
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
    Output("offcanvas", "is_open", allow_duplicate=True),
    Input("btn-apply", "n_clicks"),
    State("flt-divisions", "value"),
    State("flt-years", "value"),
    State("flt-markets", "value"),
    State("flt-horizon", "value"),
    prevent_initial_call=True,
)
def apply_filters(_n, divisions, years, markets, horizon):
    years = (
        list(years) if years and list(years) != [W_FIRST_YEAR, W_LAST_YEAR] else None
    )
    return {
        "divisions": divisions or [],
        "years": years,
        "markets": (markets or ["National average"])[:4],
        "horizon": horizon,
    }, False


@app.callback(
    Output("store-filters", "data", allow_duplicate=True),
    Output("flt-divisions", "value"),
    Output("flt-years", "value"),
    Output("flt-markets", "value"),
    Output("flt-horizon", "value"),
    Input("btn-reset-filters", "n_clicks"),
    prevent_initial_call=True,
)
def reset_filters(_n):
    default = {
        "divisions": [],
        "years": None,
        "markets": ["National average"],
        "horizon": 16,
    }
    return default, [], [W_FIRST_YEAR, W_LAST_YEAR], ["National average"], 16


@app.callback(
    Output("active-filters", "children"),
    Input("store-filters", "data"),
    Input("dd-district", "value"),
    Input("dd-crop", "value"),
)
def show_active_filters(flt, district, crop):
    return [
        html.I(className="bi bi-funnel me-1"),
        filters_text(flt, district, CROPS[crop]["name"]),
    ]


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
    # Flask's reloader starts the app twice; only start the scheduler in the serving process
    if not SETTINGS.app_debug or os.environ.get("WERKZEUG_RUN_MAIN") == "true":
        _start_scheduler()
    print(f"[app] LLM: {CLIENT.describe()}")
    print(f"[app] Open http://{SETTINGS.app_host}:{SETTINGS.app_port}")
    app.run(host=SETTINGS.app_host, port=SETTINGS.app_port, debug=SETTINGS.app_debug)
