"""Data quality tab (Task A): quality summary card, cleaning log, schema inspection and a live query benchmark."""

from __future__ import annotations

import json
import time
from functools import lru_cache

import dash_bootstrap_components as dbc
import pandas as pd
from dash import Input, Output, State, callback, dcc, html
from dash.exceptions import PreventUpdate

from backend import quality, schema
from backend.config import SETTINGS
from backend.data_store import STORE
from backend.query_engine import QUERY_LOG, aggregate

from .common import card, kpi, table_component

layout = html.Div([
    html.Div(id="tab-data", className="pt-3"),
    dbc.Row([
        dbc.Col(card("Schema inspection", [
            dbc.RadioItems(id="schema-dataset", options=[{"label": n.title(), "value": n} for n in ("weather", "yields", "prices")],
                           value="weather", inline=True, className="mb-2"),
            html.Div(id="schema-table"),
            html.Details([html.Summary("Schema JSON passed to the LLM"), html.Pre(id="schema-json", className="small mt-2",
                                                                                  style={"maxHeight": "260px", "overflow": "auto"})]),
        ]), lg=7),
        dbc.Col(card("Query engine benchmark (in-memory PyArrow)", [
            html.Div("Runs a direct group-by and a filtered aggregation on the full weather table and logs the time.",
                     className="muted mb-2"),
            dbc.Button([html.I(className="bi bi-speedometer2 me-1"), "Run benchmark"], id="btn-bench", size="sm",
                       color="success", className="mb-2"),
            dcc.Loading(html.Div(id="bench-out")),
        ]), lg=5),
    ]),
])


@lru_cache(maxsize=4)
def _quality(ref) -> dict:
    return quality.quality_summary(STORE)


@callback(Output("tab-data", "children"), Input("tabs", "active_tab"))
def render_quality(active):
    if active != "tab-data":
        raise PreventUpdate
    t0 = time.perf_counter()
    q = _quality(STORE.reference_date)
    ms = (time.perf_counter() - t0) * 1000
    log_path = SETTINGS.processed_dir / "cleaning_log.json"
    clean_log = json.loads(log_path.read_text()) if log_path.exists() else None
    parts = STORE.synthetic_parts()
    sources = ", ".join(f"{k}: {'/'.join(v)}" for k, v in STORE.data_sources.items())
    out_rows = pd.DataFrame(
        [{"Column": c, "IQR outliers": q["outliers"][c], "Outlier %": q["outlier_pct"][c],
          "Missing %": next(s["missing_pct"] for s in q["profile"]["column_stats"] if s["column"] == c),
          "Mean": next(s["mean"] for s in q["profile"]["column_stats"] if s["column"] == c),
          "Min": next(s["min"] for s in q["profile"]["column_stats"] if s["column"] == c),
          "Max": next(s["max"] for s in q["profile"]["column_stats"] if s["column"] == c)}
         for c in quality.NUMERIC_WEATHER]
    )
    log_items = (
        [html.Li(f"{k.replace('_', ' ')}: {v}") for k, v in clean_log.items()] if clean_log
        else [html.Li("Cleaning runs in the ETL (scripts/run_etl.py); the log is written to data/processed/cleaning_log.json.")]
    )
    return html.Div([
        dbc.Row([
            dbc.Col(kpi("Observed weather rows", f"{q['rows']:,}", f"{q['districts']} districts · {q['first_date']} → {q['last_date']}"), md=3, className="mb-3"),
            dbc.Col(kpi("Missing cells", f"{q['missing_cells_pct']:.2f}%", "after cleaning"), md=3, className="mb-3"),
            dbc.Col(kpi("Duplicate (district, date)", f"{q['duplicate_keys']:,}", "removed in ETL"), md=3, className="mb-3"),
            dbc.Col(kpi("Profiling time", f"{ms:.0f} ms", f"Demo datasets: {', '.join(parts) or 'none'}"), md=3, className="mb-3"),
        ]),
        dbc.Row([
            dbc.Col(card("Data quality summary (IQR rule, k = 1.5)", [
                table_component(out_rows),
                html.Div("Rain has many IQR 'outliers' because most days are dry: heavy-rain days are real events, so they are kept "
                         "and flagged rather than removed.", className="muted mt-2"),
            ]), lg=7),
            dbc.Col(card("Cleaning steps (last ETL run)", [html.Ul(log_items, className="mb-2"),
                                                           html.Div(f"Sources: {sources}", className="muted")]), lg=5),
        ]),
    ])


@callback(Output("schema-table", "children"), Output("schema-json", "children"),
          Input("tabs", "active_tab"), Input("schema-dataset", "value"))
def render_schema(active, name):
    if active != "tab-data":
        raise PreventUpdate
    STORE.ensure_loaded()
    sch = schema.inspect_table(name, schema.store_table(STORE, name))
    return table_component(schema.schema_frame(sch)), json.dumps(json.loads(schema.schema_for_prompt(STORE))[name], indent=1, ensure_ascii=False)


@callback(Output("bench-out", "children"), Input("btn-bench", "n_clicks"), State("store-filters", "data"), prevent_initial_call=True)
def run_bench(_n, flt):
    ref = STORE.reference_date
    runs = []
    for _ in range(3):
        _, m1 = aggregate("weather", ["division"], {"tmax": ["mean", "max", "min"], "rain_mm": ["sum", "count"]})
        _, m2 = aggregate("weather", ["district"], {"rain_mm": ["sum", "mean"], "tmax": ["max"]},
                          filters={"division": ["Rajshahi", "Rangpur"]},
                          ranges={"date": (f"{ref.year - 1}-01-01", str(ref)), "tmax": (25, None)})
        runs.append((m1, m2))
    rows = []
    for label, idx in (("Direct group-by (8 divisions × 5 metrics)", 0), ("Filtered: 2 divisions, date + tmax range", 1)):
        ms = [r[idx]["ms"] for r in runs]
        m = runs[-1][idx]
        rows.append({"Query": label, "Rows scanned": f"{m['rows_scanned']:,}", "Rows matched": f"{m['rows_matched']:,}",
                     "Best ms": min(ms), "Median ms": sorted(ms)[1], "< 500 ms": "yes" if max(ms) < 500 else "no"})
    recent = pd.DataFrame(list(QUERY_LOG)[-6:])[["mode", "rows_scanned", "rows_matched", "rows_returned", "ms"]]
    return html.Div([table_component(pd.DataFrame(rows)), html.Div("Recent query log", className="section-title mt-3"),
                     table_component(recent)])
