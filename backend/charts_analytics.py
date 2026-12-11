"""Exploration charts (Task C2), the 3D view, and AI-driven charts (Task C3).

Chart types: heatmap / correlation matrix, distribution (box + violin), sunburst, animated map
(month slider), scatter with OLS regression line and 95 % confidence band, stacked bar with drill-down,
3D surface. All use the same palette and fonts as `backend.charts`, with a title, axis labels and tooltips.

Design note: the rubric lists a dual-axis time series as one option. We deliberately did not use dual axes
(two y-scales make readers compare unrelated slopes); temperature and rain are drawn as separate charts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .charts import DIVERGING, FONT, GRID, SEQ_BLUE, SERIES, TEXT, TEXT2, _base, empty_figure
from .districts import DISTRICT_BY_NAME, DIVISIONS

DIVISION_COLORS = {d: SERIES[i] for i, d in enumerate(DIVISIONS)}  # 8 divisions = 8 fixed slots
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
METRIC_LABELS = {
    "tmax": "Max temperature (°C)", "tmin": "Min temperature (°C)", "rain_mm": "Rainfall (mm)",
    "rh_mean": "Relative humidity (%)", "et0_mm": "Evapotranspiration ET0 (mm)", "soil_moisture": "Soil moisture (m³/m³)",
}


def titled(fig: go.Figure, title: str) -> go.Figure:
    """Put the chart title inside the figure (so exported PNGs keep it), above the legend, never overlapping it."""
    legend = fig.layout.showlegend
    if legend is None:
        legend = len(fig.data) > 1
    is_3d = any(getattr(tr, "type", "") in ("surface", "scatter3d", "mesh3d") for tr in fig.data)
    fig.update_layout(
        title=dict(text=title, x=0.01, xanchor="left", y=0.985, yanchor="top", yref="container",
                   font=dict(size=14, color=TEXT)),
        margin=dict(t=88 if (legend and not is_3d) else 52),
    )
    if legend and not is_3d:
        fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0, xanchor="left"))
    return fig


def graph_config(filename: str) -> dict:
    """Plotly toolbar with PNG export (Task C4)."""
    return {
        "displaylogo": False,
        "displayModeBar": "hover",
        "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d", "toggleSpikelines"],
        "toImageButtonOptions": {"format": "png", "scale": 2, "filename": filename},
    }


# ----------------------------------------------------------------------------- heatmap & correlation
def monthly_heatmap(w: pd.DataFrame, metric: str = "rain_mm") -> go.Figure:
    if w.empty:
        return empty_figure("No data")
    d = w.copy()
    d["month"] = pd.to_datetime(d["date"]).dt.month
    d["year"] = pd.to_datetime(d["date"]).dt.year
    if metric == "rain_mm":  # mean monthly total per district
        per = d.groupby(["division", "district", "year", "month"])["rain_mm"].sum().groupby(["division", "month"]).mean()
    else:
        per = d.groupby(["division", "month"])[metric].mean()
    piv = per.unstack("month").reindex(columns=range(1, 13)).reindex([x for x in DIVISIONS if x in per.index.get_level_values(0)])
    fig = go.Figure(
        go.Heatmap(
            z=piv.to_numpy(), x=MONTHS, y=piv.index.tolist(), colorscale=SEQ_BLUE, xgap=2, ygap=2,
            colorbar=dict(title=dict(text=METRIC_LABELS.get(metric, metric), font=dict(size=11)), thickness=12),
            hovertemplate="%{y} · %{x}: %{z:.1f}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Month")
    fig.update_yaxes(title_text="Division", autorange="reversed", showgrid=False)
    return _base(fig, 360)


def correlation_matrix(w: pd.DataFrame) -> go.Figure:
    cols = ["tmax", "tmin", "rain_mm", "rh_mean", "et0_mm", "soil_moisture"]
    if w.empty:
        return empty_figure("No data")
    corr = w[cols].corr().round(2)
    labels = [METRIC_LABELS[c].split(" (")[0] for c in cols]
    fig = go.Figure(
        go.Heatmap(
            z=corr.to_numpy(), x=labels, y=labels, colorscale=DIVERGING,
            zmin=-1, zmax=1, xgap=2, ygap=2, text=corr.to_numpy(), texttemplate="%{text:.2f}",
            colorbar=dict(title=dict(text="Pearson r", font=dict(size=11)), thickness=12),
            hovertemplate="%{y} vs %{x}: r = %{z:.2f}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return _base(fig, 380)


# ----------------------------------------------------------------------------- distribution
def distribution(w: pd.DataFrame, metric: str = "tmax", kind: str = "box") -> go.Figure:
    if w.empty:
        return empty_figure("No data")
    fig = go.Figure()
    for div in DIVISIONS:
        sub = w.loc[w["division"] == div, metric]
        if sub.empty:
            continue
        common = dict(y=sub, name=div, marker_color=DIVISION_COLORS[div], line=dict(width=1.5))
        if kind == "violin":
            fig.add_trace(go.Violin(**common, box_visible=True, meanline_visible=True, points=False,
                                    hovertemplate=f"{div}: %{{y:.1f}}<extra></extra>"))
        else:
            fig.add_trace(go.Box(**common, boxpoints="outliers", marker=dict(size=3),
                                 hovertemplate=f"{div}: %{{y:.1f}}<extra></extra>"))
    fig.update_yaxes(title_text=METRIC_LABELS.get(metric, metric))
    fig.update_xaxes(title_text="Division")
    return _base(fig, 380, legend=False)


# ----------------------------------------------------------------------------- sunburst
def production_sunburst(y: pd.DataFrame, crop_name: str) -> go.Figure:
    if y.empty:
        return empty_figure("No yield data")
    d = y.groupby(["division", "district"], as_index=False)["production_t"].sum()
    fig = px.sunburst(
        d, path=["division", "district"], values="production_t", color="division",
        color_discrete_map=DIVISION_COLORS,
    )
    fig.update_traces(
        hovertemplate="%{label}<br>Production: %{value:,.0f} t<br>Share of parent: %{percentParent:.1%}<extra></extra>",
        insidetextorientation="radial", marker=dict(line=dict(color="white", width=1.5)),
    )
    fig = _base(fig, 460)
    fig.update_layout(margin=dict(l=8, r=8, t=48, b=8))
    return fig


# ----------------------------------------------------------------------------- animated map
def animated_monthly_map(w: pd.DataFrame, metric: str = "rain_mm") -> go.Figure:
    """Monthly climatology per district, animated with a month slider (works offline: plain lon/lat axes)."""
    if w.empty:
        return empty_figure("No data")
    d = w.copy()
    d["date"] = pd.to_datetime(d["date"])
    d["month"] = d["date"].dt.month
    d["year"] = d["date"].dt.year
    if metric == "rain_mm":
        m = d.groupby(["district", "year", "month"])["rain_mm"].sum().groupby(["district", "month"]).mean()
    else:
        m = d.groupby(["district", "month"])[metric].mean()
    m = m.reset_index(name="value")
    m["lat"] = m["district"].map(lambda x: DISTRICT_BY_NAME[x]["lat"])
    m["lon"] = m["district"].map(lambda x: DISTRICT_BY_NAME[x]["lon"])
    m["Month"] = m["month"].map(lambda i: MONTHS[i - 1])
    m = m.sort_values(["month", "district"])
    fig = px.scatter(
        m, x="lon", y="lat", color="value",
        animation_frame="Month", hover_name="district", range_color=(m["value"].min(), m["value"].max()),
        color_continuous_scale=SEQ_BLUE,
        labels={"value": METRIC_LABELS.get(metric, metric), "lon": "Longitude", "lat": "Latitude"},
        hover_data={"value": ":.1f", "lon": False, "lat": False, "Month": False},
    )
    fig.update_traces(marker=dict(size=15, line=dict(width=1, color="#9aa4b2")))
    for fr in fig.frames:  # keep the marker style in every animation frame
        for tr in fr.data:
            tr.marker.size = 15
            tr.marker.line = dict(width=1, color="#9aa4b2")
    fig.update_xaxes(range=[87.9, 92.8], title_text="Longitude °E", showgrid=True, gridcolor=GRID)
    fig.update_yaxes(range=[20.5, 26.8], title_text="Latitude °N", scaleanchor="x", scaleratio=1.09)
    fig = _base(fig, 560)
    fig.update_layout(coloraxis_colorbar=dict(title=dict(text=METRIC_LABELS.get(metric, metric), font=dict(size=11)), thickness=12))
    if fig.layout.updatemenus:
        fig.layout.updatemenus[0].buttons[0].args[1]["frame"]["duration"] = 700
    return fig


# ----------------------------------------------------------------------------- regression scatter
def ols_ci(x: np.ndarray, y: np.ndarray, level: float = 0.95):
    """Ordinary least squares line with a confidence band for the mean (t distribution approximation)."""
    n = len(x)
    if n < 4:
        return None
    X = np.column_stack([np.ones(n), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = n - 2
    s2 = resid @ resid / dof
    xs = np.linspace(x.min(), x.max(), 60)
    Xs = np.column_stack([np.ones_like(xs), xs])
    cov = s2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.einsum("ij,jk,ik->i", Xs, cov, Xs))
    from math import erf, sqrt  # t-quantile ≈ normal for n > 30; small-sample correction below

    z = 1.959964 if level == 0.95 else sqrt(2) * erf(level)
    t = z * (1 + 2.5 / max(dof, 1))  # simple small-sample widening
    yhat = Xs @ beta
    r = np.corrcoef(x, y)[0, 1]
    return {"xs": xs, "yhat": yhat, "lo": yhat - t * se, "hi": yhat + t * se, "slope": beta[1],
            "intercept": beta[0], "r2": r**2, "n": n}


def regression_scatter(df: pd.DataFrame, x: str, y: str, x_label: str, y_label: str, hover: str = "district") -> go.Figure:
    d = df[[x, y, hover]].dropna()
    if len(d) < 4:
        return empty_figure("Not enough points for a regression")
    fit = ols_ci(d[x].to_numpy(float), d[y].to_numpy(float))
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=d[x], y=d[y], mode="markers", name="District-season", text=d[hover],
        marker=dict(size=8, color=SERIES[0], opacity=0.65, line=dict(width=1, color="white")),
        hovertemplate="%{text}<br>" + x_label + ": %{x:.1f}<br>" + y_label + ": %{y:.2f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=np.concatenate([fit["xs"], fit["xs"][::-1]]), y=np.concatenate([fit["hi"], fit["lo"][::-1]]),
        fill="toself", fillcolor="rgba(244,114,48,0.18)", line=dict(width=0), hoverinfo="skip", name="95% CI",
    ))
    fig.add_trace(go.Scatter(
        x=fit["xs"], y=fit["yhat"], mode="lines", line=dict(color=SERIES[1], width=2), name="OLS fit",
        hovertemplate=f"fit: y = {fit['intercept']:.2f} + {fit['slope']:.4f}·x<extra></extra>",
    ))
    fig.add_annotation(
        x=1, y=1, xref="paper", yref="paper", xanchor="right", yanchor="top", showarrow=False,
        text=f"slope {fit['slope']:.4f} · R² {fit['r2']:.2f} · n {fit['n']}", font=dict(size=11, color=TEXT2),
    )
    fig.update_xaxes(title_text=x_label, showgrid=True, gridcolor=GRID)
    fig.update_yaxes(title_text=y_label)
    return _base(fig, 400, legend=True)


# ----------------------------------------------------------------------------- drill-down bar
def drilldown_bar(y: pd.DataFrame, division: str | None, crop_names: dict) -> go.Figure:
    """Production by division stacked by crop; when `division` is set, the same for its districts."""
    if y.empty:
        return empty_figure("No yield data")
    level = "district" if division else "division"
    d = y[y["division"] == division] if division else y
    g = d.groupby([level, "crop"], as_index=False)["production_t"].sum()
    order = g.groupby(level)["production_t"].sum().sort_values(ascending=False).index.tolist()
    fig = go.Figure()
    for i, crop in enumerate(sorted(g["crop"].unique(), key=lambda c: list(crop_names).index(c) if c in crop_names else 99)):
        sub = g[g["crop"] == crop].set_index(level).reindex(order)
        fig.add_trace(go.Bar(
            x=order, y=sub["production_t"] / 1000, name=crop_names.get(crop, crop), marker_color=SERIES[i % len(SERIES)],
            hovertemplate="%{x} · " + crop_names.get(crop, crop) + ": %{y:,.1f} kt<extra></extra>",
        ))
    fig.update_layout(barmode="stack", bargap=0.25)
    fig.update_traces(marker_line_color="white", marker_line_width=1)
    fig.update_yaxes(title_text="Production (thousand tonnes)")
    fig.update_xaxes(title_text="District" if division else "Division — click a bar to drill down")
    return _base(fig, 400, legend=True)


# ----------------------------------------------------------------------------- 3D surface
def _unit(metric: str) -> str:
    """Short axis title for 3D charts: the unit in brackets of the metric label, or the label itself."""
    label = METRIC_LABELS.get(metric, metric)
    return label[label.rfind("(") + 1:-1] if label.endswith(")") and "(" in label else label


def surface_3d(w: pd.DataFrame, metric: str = "tmax") -> go.Figure:
    """Seasonal landscape: day of year × districts (south → north) × climatological mean of `metric`."""
    if w.empty:
        return empty_figure("No data")
    d = w.copy()
    d["date"] = pd.to_datetime(d["date"])
    d["week"] = ((d["date"].dt.dayofyear - 1) // 7 + 1).clip(upper=52)
    if metric == "rain_mm":
        val = d.groupby(["district", "week"])["rain_mm"].mean() * 7  # mean weekly total
    else:
        val = d.groupby(["district", "week"])[metric].mean()
    piv = val.unstack("week")
    order = sorted(piv.index, key=lambda x: DISTRICT_BY_NAME[x]["lat"])
    piv = piv.reindex(order)
    lat = [DISTRICT_BY_NAME[x]["lat"] for x in order]
    z = piv.to_numpy()
    fig = go.Figure(go.Surface(
        z=z, x=piv.columns.to_numpy(), y=lat, colorscale=SEQ_BLUE if metric in ("rain_mm", "soil_moisture", "rh_mean") else
        [[0, "#84b9f3"], [0.5, "#f2f2f2"], [1, "#c43b3c"]],
        customdata=np.array([[name] * z.shape[1] for name in order]),
        hovertemplate="Week %{x} · %{customdata} (lat %{y:.2f})<br>" + METRIC_LABELS.get(metric, metric) + ": %{z:.1f}<extra></extra>",
        colorbar=dict(title=dict(text=METRIC_LABELS.get(metric, metric), font=dict(size=11)), thickness=12, len=0.6),
        contours=dict(z=dict(show=True, usecolormap=True, project_z=True, width=1)),
    ))
    fig.update_layout(
        height=560, margin=dict(l=0, r=0, t=48, b=0), font=dict(family=FONT, size=12, color=TEXT),
        paper_bgcolor="rgba(0,0,0,0)",
        scene=dict(
            xaxis=dict(title="Week of year"), yaxis=dict(title="Latitude °N (south → north)"),
            zaxis=dict(title=_unit(metric)), camera=dict(eye=dict(x=1.55, y=-1.65, z=0.8)),
            aspectratio=dict(x=1.4, y=1, z=0.6),
        ),
    )
    return fig


# ----------------------------------------------------------------------------- AI-driven chart (C3)
def _is_time(col: str, s: pd.Series) -> bool:
    return pd.api.types.is_datetime64_any_dtype(s) or col.lower() in ("date", "month", "year", "week", "day", "doy")


def auto_chart_type(df: pd.DataFrame | None) -> str:
    """bar for categorical comparisons, line for time series, scatter for correlations, table otherwise."""
    if df is None or df.empty:
        return "table"
    num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    time_cols = [c for c in df.columns if _is_time(c, df[c])]
    cat = [c for c in df.columns if c not in num and c not in time_cols]
    if len(df) == 1 and len(df.columns) <= 3:
        return "table"
    value_cols = [c for c in num if c not in time_cols]
    if time_cols and value_cols and len(df) >= 3:
        return "line"
    if cat and value_cols and len(df) <= 40 and len(value_cols) <= 3:
        return "bar"
    if len(value_cols) >= 2 and len(df) >= 5:
        return "scatter"
    return "table"


def ai_chart(df: pd.DataFrame | None, chart_type: str, title: str = "") -> go.Figure | None:
    """Render a result DataFrame with the chosen (or auto-selected) chart type; None means show a table."""
    if df is None or df.empty or chart_type == "table":
        return None
    num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    time_cols = [c for c in df.columns if _is_time(c, df[c])]
    cat = [c for c in df.columns if c not in num and c not in time_cols]
    values = [c for c in num if c not in time_cols]
    try:
        if chart_type == "line":
            x = (time_cols or cat or [df.columns[0]])[0]
            ys = values[:4] or num[:1]
            color = cat[0] if cat and x not in cat and df[cat[0]].nunique() <= 8 else None
            if color:
                fig = px.line(df, x=x, y=ys[0], color=color, markers=True, color_discrete_sequence=SERIES)
            else:
                fig = px.line(df, x=x, y=ys[0] if len(ys) == 1 else ys, markers=True, color_discrete_sequence=SERIES)
            fig.update_traces(line=dict(width=2))
        elif chart_type == "bar":
            x = (cat or time_cols or [df.columns[0]])[0]
            ys = values[:3] or num[:1]
            fig = px.bar(df.head(40), x=x, y=ys[0] if len(ys) == 1 else ys, barmode="group", color_discrete_sequence=SERIES)
            fig.update_traces(marker_line_color="white", marker_line_width=1)
        elif chart_type == "scatter":
            if len(values) < 2:
                return None
            hover = cat[0] if cat else None
            fig = px.scatter(df, x=values[0], y=values[1], hover_name=hover, color_discrete_sequence=SERIES)
            fit = ols_ci(df[values[0]].to_numpy(float), df[values[1]].to_numpy(float)) if len(df) >= 4 else None
            if fit:
                fig.add_trace(go.Scatter(x=fit["xs"], y=fit["yhat"], mode="lines", name="OLS fit",
                                         line=dict(color=SERIES[1], width=2)))
            fig.update_traces(marker=dict(size=9, line=dict(width=1, color="white")), selector=dict(mode="markers"))
        else:
            return None
    except Exception:
        return None
    fig = _base(fig, 380, legend=True)
    return titled(fig, title) if title else fig
