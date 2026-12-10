"""Plotly figure builders. One axis per chart, thin marks, recessive grid, fixed categorical order."""

from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .config import SETTINGS
from .districts import DISTRICT_ALIASES, resolve_district

# Validated categorical order (blue, orange, aqua, yellow, magenta, green, violet, red)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIVERGING = [[0.0, "#c43b3c"], [0.25, "#ec8a8a"], [0.5, "#efefef"], [0.75, "#84b9f3"], [1.0, "#1b64be"]]
STATUS = {"good": "#0aac23", "warning": "#fbb315", "serious": "#f18a59", "critical": "#dc3c3d"}
RISK_COLOR = {"Low": STATUS["good"], "Moderate": STATUS["warning"], "High": STATUS["critical"]}
TEXT, TEXT2, GRID = "#191919", "#666666", "#ececec"
FONT = "Inter, system-ui, 'Segoe UI', 'Noto Sans Bengali UI', 'Nirmala UI', sans-serif"


def _base(fig: go.Figure, height: int = 320, legend: bool = False) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=48, r=16, t=28, b=36),
        font=dict(family=FONT, size=12, color=TEXT),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None, font=dict(color=TEXT2)),
        hoverlabel=dict(bgcolor="white", font=dict(family=FONT, color=TEXT)),
    )
    fig.update_xaxes(showgrid=False, linecolor="#cccccc", tickfont=dict(color=TEXT2), title_font=dict(color=TEXT2))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=TEXT2), title_font=dict(color=TEXT2))
    return fig


def empty_figure(message: str, height: int = 260) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, font=dict(color=TEXT2, size=13))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _base(fig, height)


def _forecast_shade(fig: go.Figure, start, end, label: str) -> None:
    fig.add_vrect(x0=start, x1=end, fillcolor="#257de0", opacity=0.06, line_width=0, layer="below")
    fig.add_annotation(
        x=start, y=1, yref="paper", xanchor="left", yanchor="bottom", showarrow=False,
        text=label, font=dict(size=11, color=TEXT2),
    )


# ----------------------------------------------------------------------------- weather
def temperature_chart(df: pd.DataFrame, forecast_start, lang: str = "en") -> go.Figure:
    if df.empty:
        return empty_figure("No weather data")
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])
    names = ("সর্বোচ্চ", "সর্বনিম্ন") if lang == "bn" else ("Max", "Min")
    fig = go.Figure()
    for col, name, color in (("tmax", names[0], SERIES[1]), ("tmin", names[1], SERIES[0])):
        fig.add_trace(
            go.Scatter(
                x=d["date"], y=d[col], name=name, mode="lines+markers",
                line=dict(color=color, width=2), marker=dict(size=5),
                hovertemplate=f"{name}: %{{y:.1f}}°C<extra></extra>",
            )
        )
        last = d.iloc[-1]
        fig.add_annotation(
            x=last["date"], y=last[col], text=f"{name}", showarrow=False, xanchor="left", xshift=6,
            font=dict(size=11, color=TEXT2),
        )
    _forecast_shade(fig, pd.Timestamp(forecast_start), d["date"].max(), "পূর্বাভাস →" if lang == "bn" else "Forecast →")
    fig.update_layout(hovermode="x unified")
    fig.update_yaxes(title_text="°C")
    fig = _base(fig, 290, legend=True)
    fig.update_layout(margin=dict(r=56))
    return fig


def rain_chart(df: pd.DataFrame, forecast_start, lang: str = "en") -> go.Figure:
    if df.empty:
        return empty_figure("No weather data")
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])
    label = "বৃষ্টি" if lang == "bn" else "Rain"
    fig = go.Figure(
        go.Bar(
            x=d["date"], y=d["rain_mm"], name=label, marker=dict(color=SERIES[0], cornerradius=4),
            hovertemplate=f"%{{x|%d %b}} · {label}: %{{y:.1f}} mm<extra></extra>",
        )
    )
    fig.add_hline(y=44, line=dict(color=STATUS["critical"], width=1, dash="dot"),
                  annotation_text="44 mm = heavy" if lang != "bn" else "৪৪ মিমি = ভারী বৃষ্টি",
                  annotation_position="top left", annotation_font=dict(size=10, color=TEXT2))
    _forecast_shade(fig, pd.Timestamp(forecast_start) - pd.Timedelta(hours=12), d["date"].max(), "পূর্বাভাস →" if lang == "bn" else "Forecast →")
    fig.update_layout(bargap=0.25)
    fig.update_yaxes(title_text="mm", rangemode="tozero")
    return _base(fig, 250)


# ----------------------------------------------------------------------------- maps
@lru_cache(maxsize=1)
def _geojson():
    path = SETTINGS.geojson_path
    if not path.exists():
        return None
    try:
        gj = json.loads(path.read_text(encoding="utf-8"))
        field = SETTINGS.geojson_name_field
        for feat in gj.get("features", []):
            raw = feat.get("properties", {}).get(field, "")
            feat["id"] = resolve_district(str(raw)) or DISTRICT_ALIASES.get(str(raw).lower(), str(raw))
        return gj
    except Exception as exc:  # bad file -> fall back to points
        print(f"[map] Could not read GeoJSON {path}: {exc}")
        return None


def district_map(
    df: pd.DataFrame,
    value_col: str,
    title: str,
    hover_cols: list[str] | None = None,
    diverging: bool = False,
    discrete_colors: dict | None = None,
    height: int = 520,
) -> go.Figure:
    """Choropleth if data/geo/bd_districts.geojson exists, otherwise sized points at district HQs."""
    if df.empty:
        return empty_figure("No data for this selection", height)
    if SETTINGS.map_mode == "offline":
        return _offline_map(df, value_col, title, hover_cols or [], diverging, discrete_colors, height)
    gj = _geojson()
    hover = {c: True for c in (hover_cols or [])}
    common = dict(
        hover_name="district",
        hover_data={**hover, "lat": False, "lon": False} if "lat" in df else hover,
        center={"lat": 23.7, "lon": 90.3},
        zoom=5.6,
        map_style="carto-positron",
        height=height,
    )
    if discrete_colors:
        color_kw = dict(color=value_col, color_discrete_map=discrete_colors,
                        category_orders={value_col: list(discrete_colors)})
    elif diverging:
        lim = float(np.nanmax(np.abs(df[value_col]))) or 1.0
        color_kw = dict(color=value_col, color_continuous_scale=DIVERGING, range_color=(-lim, lim))
    else:
        color_kw = dict(color=value_col, color_continuous_scale=SEQ_BLUE)

    if gj is not None:
        fig = px.choropleth_map(df, geojson=gj, locations="district", opacity=0.85, **color_kw, **common)
        fig.update_traces(marker_line_width=0.6, marker_line_color="white")
    else:
        fig = px.scatter_map(df, lat="lat", lon="lon", **color_kw, **common)
        fig.update_traces(marker=dict(size=15, opacity=0.9))
    fig.update_layout(
        margin=dict(l=0, r=0, t=8, b=0),
        font=dict(family=FONT, size=12, color=TEXT),
        coloraxis_colorbar=dict(title=dict(text=title, font=dict(size=11)), thickness=12, len=0.6),
        legend=dict(title=None, orientation="h", y=0.02, x=0.02, bgcolor="rgba(255,255,255,0.85)"),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def _offline_map(df, value_col, title, hover_cols, diverging, discrete_colors, height) -> go.Figure:
    """Tile-free map (plain lon/lat plot) for computers without internet. Same colors as the tile map."""
    d = df.copy()
    hover = "<b>%{customdata[0]}</b>" + "".join(
        f"<br>{c}: %{{customdata[{i + 1}]}}" for i, c in enumerate(hover_cols)
    ) + "<extra></extra>"
    custom = lambda sub: np.stack([sub["district"], *[sub[c] for c in hover_cols]], axis=1)
    fig = go.Figure()
    if discrete_colors:
        for cat, color in discrete_colors.items():
            sub = d[d[value_col].astype(str) == cat]
            if sub.empty:
                continue
            fig.add_trace(go.Scatter(
                x=sub["lon"], y=sub["lat"], mode="markers", name=cat, customdata=custom(sub), hovertemplate=hover,
                marker=dict(size=16, color=color, line=dict(width=2, color="white")),
            ))
    else:
        if diverging:
            lim = float(np.nanmax(np.abs(d[value_col]))) or 1.0
            cs, cmin, cmax = DIVERGING, -lim, lim
        else:
            cs, cmin, cmax = SEQ_BLUE, float(d[value_col].min()), float(d[value_col].max())
        fig.add_trace(go.Scatter(
            x=d["lon"], y=d["lat"], mode="markers", customdata=custom(d), hovertemplate=hover, showlegend=False,
            marker=dict(size=16, color=d[value_col], colorscale=cs, cmin=cmin, cmax=cmax,
                        line=dict(width=2, color="white"),
                        colorbar=dict(title=dict(text=title, font=dict(size=11)), thickness=12, len=0.6)),
        ))
    fig.update_xaxes(visible=False, range=[87.9, 92.8])
    fig.update_yaxes(visible=False, range=[20.6, 26.8], scaleanchor="x", scaleratio=1.09)
    fig = _base(fig, height, legend=bool(discrete_colors))
    fig.update_layout(margin=dict(l=8, r=8, t=8, b=8), legend=dict(orientation="h", y=0.02, x=0.02))
    return fig


# ----------------------------------------------------------------------------- yields
def yield_trend_chart(df: pd.DataFrame, title_unit: str = "t/ha") -> go.Figure:
    if df.empty:
        return empty_figure("No yield history")
    d = df.sort_values("year")
    fig = go.Figure(
        go.Scatter(
            x=d["year"], y=d["yield_t_ha"], mode="lines+markers", line=dict(color=SERIES[0], width=2),
            marker=dict(size=7), hovertemplate="%{x}: %{y:.2f} " + title_unit + "<extra></extra>",
        )
    )
    fig.update_yaxes(title_text=title_unit)
    fig.update_xaxes(dtick=2)
    return _base(fig, 260)


def ranked_bar(df: pd.DataFrame, label_col: str, value_col: str, unit: str, n: int = 12) -> go.Figure:
    if df.empty:
        return empty_figure("No data")
    d = df.nlargest(n, value_col).iloc[::-1]
    fig = go.Figure(
        go.Bar(
            x=d[value_col], y=d[label_col], orientation="h", marker=dict(color=SERIES[0], cornerradius=4),
            hovertemplate="%{y}: %{x:,.2f} " + unit + "<extra></extra>",
            text=d[value_col].map(lambda v: f"{v:,.2f}" if v < 100 else f"{v:,.0f}"), textposition="outside",
            textfont=dict(size=10, color=TEXT2), cliponaxis=False,
        )
    )
    fig.update_xaxes(title_text=unit, showgrid=True, gridcolor=GRID)
    fig.update_yaxes(showgrid=False)
    fig = _base(fig, 24 * len(d) + 70)
    fig.update_layout(margin=dict(l=110, r=40))
    return fig


def change_bar(df: pd.DataFrame, n: int = 15) -> go.Figure:
    """Predicted change vs 5-year average for the most affected districts (diverging colors)."""
    if df.empty:
        return empty_figure("No predictions")
    d = df.nsmallest(n, "change_pct").iloc[::-1]
    lim = max(float(d["change_pct"].abs().max()), 1.0)
    fig = go.Figure(
        go.Bar(
            x=d["change_pct"], y=d["district"], orientation="h",
            marker=dict(color=d["change_pct"], colorscale=DIVERGING, cmin=-lim, cmax=lim, cornerradius=4),
            customdata=np.stack([d["predicted"], d["avg_5yr"], d["risk"]], axis=1),
            hovertemplate="%{y}: %{x:+.1f}%<br>Predicted %{customdata[0]} t/ha · 5-yr avg %{customdata[1]}"
                          "<br>Risk: %{customdata[2]}<extra></extra>",
            text=d["change_pct"].map(lambda v: f"{v:+.1f}%"), textposition="outside",
            textfont=dict(size=10, color=TEXT2), cliponaxis=False,
        )
    )
    fig.add_vline(x=0, line=dict(color="#999999", width=1))
    lo, hi = float(d["change_pct"].min()), float(d["change_pct"].max())
    fig.update_xaxes(title_text="% vs 5-year average", showgrid=True, gridcolor=GRID,
                     range=[min(lo, 0) * 1.3 - 1, max(hi, 0) * 1.3 + 1])
    fig = _base(fig, 24 * len(d) + 70)
    fig.update_layout(margin=dict(l=110, r=50))
    return fig


def importance_chart(importance: list[dict], labels: dict, lang: str = "en") -> go.Figure:
    if not importance:
        return empty_figure("Model not trained")
    d = pd.DataFrame(importance).head(8)
    d["label"] = d["feature"].map(lambda f: labels.get(f, (f, f))[1 if lang == "bn" else 0])
    d = d.iloc[::-1]
    fig = go.Figure(
        go.Bar(
            x=d["importance"], y=d["label"], orientation="h", marker=dict(color=SERIES[2], cornerradius=4),
            hovertemplate="%{y}: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Permutation importance", showgrid=True, gridcolor=GRID)
    fig = _base(fig, 300)
    fig.update_layout(margin=dict(l=210))
    return fig


# ----------------------------------------------------------------------------- prices
def price_chart(df: pd.DataFrame, markets: list[str]) -> go.Figure:
    if df.empty:
        return empty_figure("No price data")
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])
    fig = go.Figure()
    # Color follows the market (fixed slot by the market's position in the full list), not its rank here
    for market in markets:
        sub = d[d["market"] == market]
        if sub.empty:
            continue
        color = MARKET_COLORS.get(market, "#888888")
        fig.add_trace(
            go.Scatter(
                x=sub["date"], y=sub["price_tk_kg"], name=market, mode="lines",
                line=dict(color=color, width=2), hovertemplate=f"{market}: Tk %{{y:.2f}}<extra></extra>",
            )
        )
    fig.update_layout(hovermode="x unified")
    fig.update_yaxes(title_text="Tk / kg")
    return _base(fig, 330, legend=len(markets) > 1)


def seasonal_chart(df: pd.DataFrame, lang: str = "en") -> go.Figure:
    if df.empty:
        return empty_figure("No price history")
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])
    monthly = d.groupby(d["date"].dt.month)["price_tk_kg"].mean()
    idx = (monthly / monthly.mean()).reindex(range(1, 13))
    months = (
        ["জানু", "ফেব্রু", "মার্চ", "এপ্রি", "মে", "জুন", "জুলা", "আগ", "সেপ্টে", "অক্টো", "নভে", "ডিসে"]
        if lang == "bn"
        else ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    )
    fig = go.Figure(
        go.Bar(
            x=months, y=idx.values - 1, base=1, marker=dict(color=SERIES[0], cornerradius=4),
            hovertemplate="%{x}: %{customdata:.2f}× yearly average<extra></extra>", customdata=idx.values,
        )
    )
    fig.add_hline(y=1, line=dict(color="#999999", width=1))
    fig.update_yaxes(title_text="× yearly average")
    return _base(fig, 260)


# Each market keeps the same color everywhere; the national average is a neutral dark line.
MARKET_ORDER = ["Dhaka", "Chattogram", "Rajshahi", "Khulna", "Barishal", "Sylhet", "Rangpur", "Mymensingh"]
MARKET_COLORS = {"National average": "#444444", **{m: SERIES[i] for i, m in enumerate(MARKET_ORDER)}}
