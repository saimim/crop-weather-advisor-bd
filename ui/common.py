"""Shared UI helpers: translations, number formatting, cards, chart cards and the global filter text."""

from __future__ import annotations

import re

import dash_bootstrap_components as dbc
import pandas as pd
from dash import dcc, html

from backend.charts_analytics import graph_config, titled
from backend.districts import BN_DIGITS

TXT = {
    "weather": ("আবহাওয়া", "Weather"),
    "analytics": ("বিশ্লেষণ", "Analytics"),
    "map": ("ফসলের মানচিত্র", "Crop map"),
    "prices": ("বাজারদর", "Prices"),
    "risk": ("ফলনের ঝুঁকি", "Yield risk"),
    "data": ("ডেটার মান", "Data quality"),
    "ai": ("এআই সহকারী", "AI assistant"),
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
    "temp_chart": ("তাপমাত্রা: গত ২১ দিন ও পূর্বাভাস", "Temperature: last 21 days and forecast"),
    "rain_chart": ("দৈনিক বৃষ্টি: গত ২১ দিন ও পূর্বাভাস", "Daily rain: last 21 days and forecast"),
    "stage": ("ফসলের পর্যায়", "Crop stage"),
    "ask": ("জিজ্ঞাসা করুন", "Ask"),
    "reset": ("কথোপকথন মুছুন", "Reset conversation"),
    "ask_ph": ("আপনার প্রশ্ন লিখুন (বাংলা বা ইংরেজি)...", "Type your question (Bangla or English)..."),
    "presets": ("দ্রুত বিশ্লেষণ", "Quick analysis"),
    "examples": ("উদাহরণ প্রশ্ন", "Example questions"),
    "history": ("সাম্প্রতিক কথোপকথন (শেষ ৫টি)", "Conversation memory (last 5)"),
    "export_pdf": ("PDF ডাউনলোড", "Download PDF"),
    "export_word": ("Word ডাউনলোড", "Download Word"),
    "high": ("উচ্চ", "High"),
    "medium": ("মাঝারি", "Medium"),
    "info": ("তথ্য", "Info"),
}


def t(key: str, lang: str) -> str:
    bn, en = TXT[key]
    return bn if lang == "bn" else en


def num(v, lang: str, fmt: str = "{:,.1f}") -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "–"
    s = fmt.format(v)
    return s.translate(BN_DIGITS) if lang == "bn" else s


def kpi(label: str, value: str, sub: str = "") -> dbc.Card:
    return dbc.Card(
        [html.Div(label, className="kpi-label"), html.Div(value, className="kpi-value"), html.Div(sub, className="kpi-sub")],
        className="kpi h-100",
    )


def card(title, body, header_right=None) -> dbc.Card:
    header = (
        html.Div([html.Span(title), header_right], className="d-flex justify-content-between align-items-center")
        if header_right else title
    )
    return dbc.Card([dbc.CardHeader(header), dbc.CardBody(body)], className="mb-3")


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:60] or "chart"


def chart_card(fig, title: str, footer=None, graph_id: str | None = None) -> dbc.Card:
    """Chart with its title inside the figure (kept in PNG exports) and the PNG export button."""
    graph_kwargs = {"id": graph_id} if graph_id else {}
    body = [dcc.Graph(figure=titled(fig, title), config=graph_config(slug(title)), **graph_kwargs)]
    if footer:
        body.append(html.Div(footer, className="muted mt-1"))
    return dbc.Card(dbc.CardBody(body, className="p-2"), className="mb-3")


def severity_badge(sev: str, lang: str):
    icon = {"high": "bi-exclamation-octagon", "medium": "bi-exclamation-triangle", "info": "bi-info-circle"}[sev]
    return html.Span([html.I(className=f"bi {icon} me-1"), t(sev, lang)], className=f"sev-badge sev-{sev}")


def filters_text(flt: dict | None, district: str | None = None, crop: str | None = None) -> str:
    f = flt or {}
    parts = []
    if district:
        parts.append(f"District: {district}")
    if crop:
        parts.append(f"Crop: {crop}")
    parts.append("Divisions: " + (", ".join(f["divisions"]) if f.get("divisions") else "all"))
    if f.get("years"):
        parts.append(f"Years: {f['years'][0]}–{f['years'][1]}")
    if f.get("markets"):
        parts.append("Markets: " + ", ".join(f["markets"]))
    return " · ".join(parts)


def table_component(df: pd.DataFrame, max_rows: int = 50):
    d = df.head(max_rows).copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].round(2)
    return html.Div(dbc.Table.from_dataframe(d, striped=True, hover=True, size="sm"),
                    style={"maxHeight": "380px", "overflowY": "auto"})
