"""AI assistant tab.

Two modes:
* Ask the data   – natural language → pandas code (LLM) → sandbox → Markdown answer + auto-selected chart
                   with an LLM caption (Task B2, C3). Insight presets: overview, trend, anomaly (Task B3).
* Farm advisor   – ReAct agent with tools; the reasoning chain is shown in a collapsible debug panel (Task D4).

Shared: conversation memory of the last 5 interactions with a reset button (B4), an elapsed-time indicator
during inference (B5), chart-type override, and one-click PDF / Word export (C4).
"""

from __future__ import annotations

import time

import dash_bootstrap_components as dbc
import pandas as pd
import plotly.express as px
from dash import ALL, Input, Output, State, callback, clientside_callback, ctx, dcc, html, no_update
from dash.exceptions import PreventUpdate

from backend import ai_pipeline, exporters, insights, text_to_code
from backend.charts import SERIES, _base
from backend.charts_analytics import METRIC_LABELS, ai_chart, auto_chart_type, graph_config, titled
from backend.data_store import STORE
from backend.districts import crop_label, district_label
from backend.llm_client import CLIENT
from backend.sandbox import MAX_LINES_EXECUTED, TIME_LIMIT_S

from .common import filters_text, t, table_component

HISTORY_LIMIT = 5
DATA_EXAMPLES = {
    "en": [
        "Which 5 districts had the most rainfall in 2025?",
        "Monthly mean maximum temperature in Rajshahi division in 2025",
        "How many days with more than 44 mm of rain did Sylhet have in 2024?",
        "Is there a relationship between humidity and rainfall across districts?",
    ],
    "bn": [
        "২০২৫ সালে কোন ৫টি জেলায় সবচেয়ে বেশি বৃষ্টি হয়েছে?",
        "২০২৫ সালে রাজশাহী বিভাগের মাসিক গড় সর্বোচ্চ তাপমাত্রা",
        "২০২৪ সালে সিলেটে কত দিন ৪৪ মিমির বেশি বৃষ্টি হয়েছে?",
        "জেলাগুলোর আর্দ্রতা ও বৃষ্টির মধ্যে কি সম্পর্ক আছে?",
    ],
}

layout = html.Div([
    dcc.Store(id="store-ai-start", data=None),
    dcc.Interval(id="ai-timer", interval=500, disabled=True),
    dbc.Row([
        dbc.Col([
            dbc.RadioItems(id="ai-mode", inline=True, value="data", className="mb-2", persistence=True,
                           persistence_type="session",
                           options=[{"label": "Ask the data (text-to-code)", "value": "data"},
                                    {"label": "Farm advisor (reasoning agent)", "value": "advisor"}]),
            html.Div(id="ai-presets-title", className="section-title"),
            html.Div(id="ai-presets", className="ai-panel mb-2"),
            dbc.Textarea(id="ai-question", rows=3, className="mb-2"),
            dbc.Button(id="ai-ask", color="primary", className="me-2", style={"background": "#534ab7", "borderColor": "#534ab7"}),
            dbc.Button(id="ai-reset", color="secondary", outline=True, className="me-2"),
            html.Span(id="ai-thinking", className="thinking ms-2", style={"display": "none"}),
            html.Div(id="ai-examples-title", className="section-title mt-3"),
            html.Div(id="ai-examples"),
            html.Hr(),
            dcc.Loading(html.Div([dcc.Markdown(id="ai-response", className="ai-response", link_target="_blank"),
                                  html.Div(id="ai-meta", className="ai-meta")]), type="dot", color="#534ab7"),
            html.Div([
                dbc.Row([
                    dbc.Col(html.Div(id="ai-caption", className="fw-semibold mt-3"), md=8),
                    dbc.Col([html.Div("Chart type", className="nav-label mt-2"),
                             dcc.Dropdown(id="ai-chart-type", clearable=False, value="auto",
                                          options=[{"label": "Auto (recommended)", "value": "auto"}, {"label": "Bar", "value": "bar"},
                                                   {"label": "Line", "value": "line"}, {"label": "Scatter", "value": "scatter"},
                                                   {"label": "Table only", "value": "table"}])], md=4),
                ]),
                dcc.Graph(id="ai-graph", config=graph_config("ai_chart"), style={"display": "none"}),
                html.Div(id="ai-table", className="mt-2"),
            ], id="ai-chart-area", style={"display": "none"}),
            html.Details([html.Summary("Generated pandas code (ran in the sandbox)"), html.Pre(id="ai-code", className="small mt-2")],
                         id="ai-code-wrap", style={"display": "none"}, className="mt-3"),
            html.Details([html.Summary("Reasoning chain (debug)"), html.Div(id="ai-trace", className="mt-2")],
                         id="ai-trace-wrap", style={"display": "none"}, className="mt-2"),
            html.Div([
                dbc.Button(id="btn-pdf", color="secondary", outline=True, size="sm", className="me-2 mt-3"),
                dbc.Button(id="btn-word", color="secondary", outline=True, size="sm", className="mt-3"),
            ]),
        ], lg=8),
        dbc.Col([
            html.Div(id="ai-history-title", className="section-title"),
            html.Div(id="ai-history"),
            html.Hr(),
            html.Div(id="ai-model-info", className="muted"),
        ], lg=4),
    ]),
], className="pt-3")


@callback(
    Output("ai-presets-title", "children"), Output("ai-presets", "children"), Output("ai-examples-title", "children"),
    Output("ai-examples", "children"), Output("ai-question", "placeholder"), Output("ai-ask", "children"),
    Output("ai-reset", "children"), Output("btn-pdf", "children"), Output("btn-word", "children"),
    Output("ai-history-title", "children"), Output("ai-model-info", "children"),
    Input("radio-lang", "value"), Input("ai-mode", "value"),
)
def ai_static(lang, mode):
    if mode == "data":
        presets = [dbc.Button(spec["label_bn"] if lang == "bn" else spec["label_en"], id={"type": "insight", "key": key},
                              color="light", className="preset-btn border") for key, spec in insights.INSIGHTS.items()]
        examples = DATA_EXAMPLES[lang]
    else:
        presets = [dbc.Button(spec["label_bn"] if lang == "bn" else spec["label_en"], id={"type": "preset", "key": key},
                              color="light", className="preset-btn border") for key, spec in ai_pipeline.PRESETS.items()]
        examples = ai_pipeline.EXAMPLE_QUESTIONS[lang]
    chips = [dbc.Badge(q, id={"type": "example", "idx": i}, color="light", text_color="dark", className="example-chip border")
             for i, q in enumerate(examples)]
    ok, reason = CLIENT.is_configured()
    info = [
        html.Div([html.I(className="bi bi-cpu me-1"), CLIENT.describe()]),
        html.Div(reason if not ok else "Phase 1 code → Phase 2 sandbox → Phase 3 answer (data mode); ReAct tools (advisor mode).",
                 className="mt-1"),
        html.Div(f"Sandbox: AST allowlist, no imports/files/network, {TIME_LIMIT_S:.0f} s and {MAX_LINES_EXECUTED:,}-step limits.",
                 className="mt-1"),
    ]
    return (t("presets", lang), presets, t("examples", lang), chips, t("ask_ph", lang),
            [html.I(className="bi bi-send me-1"), t("ask", lang)], [html.I(className="bi bi-arrow-counterclockwise me-1"), t("reset", lang)],
            [html.I(className="bi bi-file-earmark-pdf me-1"), t("export_pdf", lang)],
            [html.I(className="bi bi-file-earmark-word me-1"), t("export_word", lang)], t("history", lang), info)


@callback(Output("ai-question", "value"), Input({"type": "example", "idx": ALL}, "n_clicks"),
          State("radio-lang", "value"), State("ai-mode", "value"), prevent_initial_call=True)
def fill_example(clicks, lang, mode):
    if not ctx.triggered_id or not any(clicks):
        raise PreventUpdate
    pool = DATA_EXAMPLES[lang] if mode == "data" else ai_pipeline.EXAMPLE_QUESTIONS[lang]
    return pool[ctx.triggered_id["idx"]]


# Elapsed-time indicator (Task B5): starts in the browser on click, ticks every 0.5 s, stops when the answer arrives
clientside_callback(
    """
    function(ask, insightClicks, presetClicks) {
        const clicked = (ask || 0) > 0 || (insightClicks || []).some(c => (c || 0) > 0) || (presetClicks || []).some(c => (c || 0) > 0);
        if (!clicked) { return [window.dash_clientside.no_update, window.dash_clientside.no_update, window.dash_clientside.no_update]; }
        return [Date.now(), false, {'display': 'inline'}];
    }
    """,
    Output("store-ai-start", "data"), Output("ai-timer", "disabled"), Output("ai-thinking", "style"),
    Input("ai-ask", "n_clicks"), Input({"type": "insight", "key": ALL}, "n_clicks"), Input({"type": "preset", "key": ALL}, "n_clicks"),
    prevent_initial_call=True,
)
clientside_callback(
    """
    function(n, start, lang) {
        if (!start) { return window.dash_clientside.no_update; }
        const s = ((Date.now() - start) / 1000).toFixed(1);
        return (lang === 'bn' ? 'এআই কাজ করছে… ' : 'Thinking… ') + s + ' s';
    }
    """,
    Output("ai-thinking", "children"), Input("ai-timer", "n_intervals"), State("store-ai-start", "data"), State("radio-lang", "value"),
)


def _memory_item(resp: dict) -> dict:
    """What is kept in the 5-turn conversation memory (and shown in the history list)."""
    item = {k: resp.get(k) for k in ("kind", "question", "code", "mode", "model", "caption", "created_at", "district", "crop")}
    item["markdown"] = (resp.get("markdown") or "")[:600]
    item["full"] = resp
    return item


@callback(
    Output("store-last-response", "data"), Output("store-ai-history", "data"),
    Output("ai-thinking", "style", allow_duplicate=True), Output("ai-timer", "disabled", allow_duplicate=True),
    Output("ai-chart-type", "value"),
    Input("ai-ask", "n_clicks"), Input({"type": "insight", "key": ALL}, "n_clicks"), Input({"type": "preset", "key": ALL}, "n_clicks"),
    State("ai-question", "value"), State("ai-mode", "value"), State("dd-district", "value"), State("dd-crop", "value"),
    State("radio-lang", "value"), State("store-ai-history", "data"), State("store-filters", "data"),
    prevent_initial_call=True,
)
def run_ai(_ask, insight_clicks, preset_clicks, question, mode, district, crop, lang, history, flt):
    trig = ctx.triggered_id
    if trig is None:
        raise PreventUpdate
    hidden = {"display": "none"}
    history = history or []
    memory = [h for h in history][-HISTORY_LIMIT:]
    t0 = time.perf_counter()
    if isinstance(trig, dict) and trig.get("type") == "insight":
        if not any(insight_clicks):
            raise PreventUpdate
        resp = insights.run_insight(trig["key"], flt, lang).to_dict()
    elif isinstance(trig, dict) and trig.get("type") == "preset":
        if not any(preset_clicks):
            raise PreventUpdate
        resp = ai_pipeline.run_preset(trig["key"], district, crop, lang).to_dict()
    else:
        if not question or not question.strip():
            msg = "অনুগ্রহ করে একটি প্রশ্ন লিখুন।" if lang == "bn" else "Please type a question first."
            return {"kind": "message", "markdown": msg}, no_update, hidden, True, "auto"
        if mode == "data":
            ctxd = {"district": district, "crop": crop, "filters": flt}
            resp = text_to_code.ask_data(question, ctxd, lang, history=memory).to_dict()
        else:
            resp = ai_pipeline.run_question(question, district, crop, lang, history=memory).to_dict()
    resp.setdefault("district", district)
    resp.setdefault("crop", crop)
    resp.setdefault("created_at", time.strftime("%Y-%m-%d %H:%M"))
    resp["filters_text"] = filters_text(flt, district, crop)
    resp["elapsed_s"] = round(time.perf_counter() - t0, 2)
    history = (history + [_memory_item(resp)])[-HISTORY_LIMIT:]
    return resp, history, hidden, True, "auto"


@callback(Output("store-ai-history", "data", allow_duplicate=True), Output("store-last-response", "data", allow_duplicate=True),
          Output("ai-question", "value", allow_duplicate=True), Input("ai-reset", "n_clicks"), prevent_initial_call=True)
def reset_conversation(_n):
    return [], None, ""


def _result_frame(resp: dict) -> pd.DataFrame | None:
    return text_to_code.frame_from_dict(resp.get("result")) if resp.get("result") else None


def _advisor_chart_frame(spec: dict) -> pd.DataFrame:
    rec = STORE.get_recent_weather(spec["district"], spec.get("days", 30))
    fc = STORE.get_forecast(spec["district"], 16)
    d = pd.concat([rec, fc], ignore_index=True)[["date", spec["metric"], "is_forecast"]]
    d["date"] = pd.to_datetime(d["date"])
    return d


def build_chart(resp: dict | None, override: str):
    """Returns (figure or None, chart_type, dataframe used, title)."""
    if not resp:
        return None, "table", None, ""
    kind = resp.get("kind")
    if kind == "advisor" and resp.get("chart"):
        spec = resp["chart"]
        d = _advisor_chart_frame(spec)
        title = f"{METRIC_LABELS.get(spec['metric'], spec['metric'])} in {spec['district']}: last 30 days and forecast"
        fig = px.bar(d, x="date", y=spec["metric"], color="is_forecast", color_discrete_sequence=SERIES) if spec["metric"] == "rain_mm" \
            else px.line(d, x="date", y=spec["metric"], color="is_forecast", markers=True, color_discrete_sequence=SERIES)
        fig.for_each_trace(lambda tr: tr.update(name="forecast" if tr.name == "True" else "observed"))
        return titled(_base(fig, 340, legend=True), title), "line", d[["date", spec["metric"]]], title
    df = _result_frame(resp)
    if df is None or df.empty:
        return None, "table", df, ""
    q = resp.get("question", "")
    title = (q[:90] + "…") if len(q) > 90 else q
    if kind == "insight" and override == "auto":
        spec = resp.get("chart") or {}
        ctype = spec.get("type", "bar")
        if spec.get("color") and spec.get("x") in df and spec["y"][0] in df:
            maker = px.line if ctype == "line" else px.bar
            fig = maker(df, x=spec["x"], y=spec["y"][0], color=spec["color"], color_discrete_sequence=SERIES,
                        **({"markers": True} if ctype == "line" else {}))
            return titled(_base(fig, 380, legend=True), title), ctype, df, title
        fig = ai_chart(df, ctype, title)
        return fig, ctype, df, title
    ctype = auto_chart_type(df) if override == "auto" else override
    return ai_chart(df, ctype, title), ctype, df, title


@callback(
    Output("ai-response", "children"), Output("ai-meta", "children"), Output("ai-chart-area", "style"),
    Output("ai-graph", "figure"), Output("ai-graph", "style"), Output("ai-table", "children"), Output("ai-caption", "children"),
    Output("ai-code", "children"), Output("ai-code-wrap", "style"), Output("ai-trace", "children"), Output("ai-trace-wrap", "style"),
    Input("store-last-response", "data"), Input("ai-chart-type", "value"), State("radio-lang", "value"),
)
def render_response(resp, override, lang):
    hide, show = {"display": "none"}, {"display": "block"}
    if not resp:
        return "", "", hide, {}, hide, None, "", "", hide, None, hide
    md = resp.get("markdown", "")
    meta = _meta_line(resp)
    fig, ctype, df, _title = build_chart(resp, override or "auto")
    has_area = fig is not None or (df is not None and not df.empty)
    table = table_component(df, 30) if df is not None and not df.empty and resp.get("kind") in ("data", "insight") else None
    caption = resp.get("caption") or ""
    if caption:
        caption = f"{caption}  (chart: {ctype})"
    code = resp.get("code") or ""
    trace = resp.get("trace") or []
    trace_view = None
    if trace:
        rows = pd.DataFrame([{"Step": s.get("step"), "Thought": s.get("thought", ""), "Action": s.get("action"),
                              "Args": str(s.get("args", ""))[:80], "Observation": (s.get("observation") or "")[:160],
                              "ms": s.get("ms", "")} for s in trace])
        trace_view = table_component(rows, 12)
    return (md, meta, show if has_area else hide, fig or {}, show if fig is not None else hide, table, caption,
            code, show if code else hide, trace_view, show if trace else hide)


def _meta_line(resp: dict) -> str:
    if resp.get("kind") == "message":
        return ""
    mode = {"llm": "AI", "offline": "Rule-based", "error": "Error"}.get(resp.get("mode"), resp.get("mode", ""))
    parts = [mode]
    if resp.get("model"):
        parts.append(resp["model"])
    if resp.get("retries"):
        parts.append(f"auto-retry ×{resp['retries']}")
    if resp.get("tools_used"):
        parts.append("tools: " + ", ".join(dict.fromkeys(resp["tools_used"])))
    if resp.get("elapsed_s") is not None:
        parts.append(f"{resp['elapsed_s']} s total")
    line = " · ".join(str(p) for p in parts)
    if resp.get("notice"):
        line += f"  ⚠ {resp['notice']}"
    return line


@callback(Output("ai-history", "children"), Input("store-ai-history", "data"), Input("radio-lang", "value"))
def render_history(history, lang):
    if not history:
        return html.Div("—", className="muted")
    items = []
    for i, h in enumerate(reversed(history)):
        idx = len(history) - 1 - i
        label = (h.get("question") or "")[:70]
        sub = f"{h.get('created_at', '')} · {h.get('kind', '')}"
        if h.get("district"):
            sub += f" · {district_label(h['district'], lang)} · {crop_label(h.get('crop') or 'boro', lang)}"
        items.append(html.Div([html.Div(label), html.Div(sub, className="muted small")],
                              id={"type": "history", "idx": idx}, className="history-item", n_clicks=0))
    return items


@callback(Output("store-last-response", "data", allow_duplicate=True), Input({"type": "history", "idx": ALL}, "n_clicks"),
          State("store-ai-history", "data"), prevent_initial_call=True)
def show_history(clicks, history):
    if not ctx.triggered_id or not any(clicks or []):
        raise PreventUpdate
    return history[ctx.triggered_id["idx"]].get("full")


def dataset_metadata() -> dict:
    STORE.ensure_loaded()
    w = STORE.weather
    return {
        "Weather": f"Open-Meteo daily weather, {w.num_rows:,} rows × {w.num_columns} columns, 64 districts, "
                   f"{w['date'][0]} to {STORE.reference_date} (+16-day forecast)",
        "Yields": f"{STORE.yields.num_rows:,} rows ({'demo' if 'yields' in STORE.synthetic_parts() else 'BBS'})",
        "Prices": f"{STORE.prices.num_rows:,} rows ({'demo' if 'prices' in STORE.synthetic_parts() else 'DAM'})",
        "Generated": time.strftime("%Y-%m-%d %H:%M"),
    }


@callback(Output("download", "data"), Input("btn-pdf", "n_clicks"), Input("btn-word", "n_clicks"),
          State("store-last-response", "data"), State("ai-chart-type", "value"), State("radio-lang", "value"),
          prevent_initial_call=True)
def export_answer(_pdf, _word, resp, override, lang):
    if not resp or resp.get("kind") == "message":
        raise PreventUpdate
    _fig, ctype, df, title = build_chart(resp, override or "auto")
    png = exporters.chart_png(df, ctype if ctype != "table" else "bar" if df is not None and len(df.columns) > 1 else "table", title)
    title_doc = "কৃষি ও আবহাওয়া বিশ্লেষণ — Crop & Weather Advisor" if lang == "bn" else "Crop & Weather Advisor — AI analysis report"
    meta = {"question": resp.get("question"), "district": resp.get("district"), "crop": resp.get("crop"),
            "created_at": resp.get("created_at"), "model": resp.get("model")}
    kw = dict(dataset=dataset_metadata(), filters=resp.get("filters_text"), chart=png, caption=resp.get("caption"),
              table=df if resp.get("kind") in ("data", "insight") else None, code=resp.get("code") or None)
    stamp = (resp.get("created_at") or "").replace(" ", "_").replace(":", "")
    if ctx.triggered_id == "btn-pdf":
        return dcc.send_bytes(exporters.to_pdf(resp.get("markdown", ""), title_doc, meta, **kw), f"ai_report_{stamp}.pdf")
    return dcc.send_bytes(exporters.to_docx(resp.get("markdown", ""), title_doc, meta, **kw), f"ai_report_{stamp}.docx")
