"""Phase 2 tools: plain Python functions the router LLM may call by name.

The LLM only chooses a tool and its arguments (JSON). Arguments are validated here, so the
model can never execute arbitrary code — this replaces the `exec()` sandbox of the earlier design.
"""

from __future__ import annotations

from datetime import timedelta

import pandas as pd

from . import knowledge, rule_engine, yield_model
from .crop_calendar import current_or_next_season, get_stage, window_text
from .data_store import STORE
from .districts import CROPS, DISTRICT_NAMES, crop_label, resolve_crop, resolve_district
from .sample_data import COMMODITY_OF_CROP


class ToolError(ValueError):
    pass


def _district(args: dict, ctx: dict, required: bool = True) -> str | None:
    raw = args.get("district") or ctx.get("district")
    d = resolve_district(raw) if raw else None
    if raw and not d:
        raise ToolError(f"Unknown district '{raw}'. Use one of the 64 district names, e.g. {', '.join(DISTRICT_NAMES[:6])} ...")
    if required and not d:
        raise ToolError("district is required")
    return d


def _crop(args: dict, ctx: dict) -> str:
    raw = args.get("crop") or ctx.get("crop")
    c = raw if raw in CROPS else resolve_crop(str(raw or ""))
    if not c:
        raise ToolError(f"Unknown crop '{raw}'. Use one of: {', '.join(CROPS)}")
    return c


# ----------------------------------------------------------------------------- tools
def get_weather_forecast(args: dict, ctx: dict) -> dict:
    district = _district(args, ctx)
    days = int(args.get("days") or 7)
    days = max(1, min(days, 16))
    s = rule_engine.summarize_forecast(district, days)
    return {"district": district, "forecast_days": days, **s}


def get_crop_advisories(args: dict, ctx: dict) -> dict:
    district, crop = _district(args, ctx), _crop(args, ctx)
    advs = rule_engine.evaluate(district, crop)
    lang = ctx.get("lang", "en")
    return {
        "district": district,
        "crop": crop,
        "advisories": [
            {"severity": a.severity, "category": a.category, "title": a.title(lang), "message": a.message(lang)}
            for a in advs
        ],
    }


def get_crop_stage(args: dict, ctx: dict) -> dict:
    crop = _crop(args, ctx)
    ref = STORE.ensure_loaded().reference_date
    stage = get_stage(crop, ref)
    hy, start, end, status = current_or_next_season(crop, ref)
    return {
        "crop": crop,
        "crop_name": crop_label(crop, ctx.get("lang", "en")),
        "date": str(ref),
        "current_stage": stage.label(ctx.get("lang", "en")) if stage else None,
        "season_status": status,
        "season_start": str(start),
        "season_end": str(end),
        "days_until_season": max((start - ref).days, 0),
        "calendar": window_text(crop, ctx.get("lang", "en")),
    }


def get_yield_outlook(args: dict, ctx: dict) -> dict:
    district, crop = _district(args, ctx), _crop(args, ctx)
    preds, info = yield_model.predict_current(crop)
    hist = STORE.get_yields(crop, district)
    history = (
        hist.sort_values("year").tail(6)[["year", "yield_t_ha", "production_t"]].round(2).to_dict("records")
        if not hist.empty
        else []
    )
    out = {
        "district": district,
        "crop": crop,
        "season_harvest_year": info.get("harvest_year"),
        "season_status": info.get("status"),
        "history_t_ha": history,
        "model_mae_t_ha": (info.get("metrics") or {}).get("mae_t_ha"),
    }
    if not preds.empty and district in set(preds["district"]):
        row = preds[preds["district"] == district].iloc[0]
        out.update(
            {
                "predicted_t_ha": float(row["predicted"]),
                "range_t_ha": [float(row["low"]), float(row["high"])],
                "avg_5yr_t_ha": float(row["avg_5yr"]),
                "change_vs_avg_pct": float(row["change_pct"]),
                "risk_level": row["risk"],
                "main_drivers": [
                    {
                        "factor": yield_model.FEATURE_LABELS.get(d["feature"], (d["feature"],))[0],
                        "this_season": d["value"],
                        "normal": d["normal"],
                    }
                    for d in row["drivers"]
                ],
            }
        )
        rank = preds.reset_index(drop=True)
        out["national_rank_worst_first"] = int(rank.index[rank["district"] == district][0]) + 1
    else:
        out["note"] = info.get("error", "No prediction available")
    return out


def get_price_trend(args: dict, ctx: dict) -> dict:
    crop = _crop(args, ctx)
    commodity = COMMODITY_OF_CROP[crop]
    market = args.get("market") or "National average"
    df = STORE.get_prices(commodity, market, days=400)
    if df.empty:
        df = STORE.get_prices(commodity, "National average", days=400)
        market = "National average"
    if df.empty:
        raise ToolError(f"No price data for {commodity}")
    df = df.sort_values("date")
    df["date"] = pd.to_datetime(df["date"])
    last = df.iloc[-1]

    def change(days: int):
        past = df[df["date"] <= last["date"] - timedelta(days=days)]
        if past.empty:
            return None
        return round((last["price_tk_kg"] / past.iloc[-1]["price_tk_kg"] - 1) * 100, 1)

    hist = STORE.get_prices(commodity, market, days=None)
    hist["date"] = pd.to_datetime(hist["date"])
    monthly = hist.groupby(hist["date"].dt.month)["price_tk_kg"].mean()
    season_idx = (monthly / monthly.mean()).round(3)
    nxt = [(last["date"].month + i - 1) % 12 + 1 for i in (1, 2, 3)]
    return {
        "crop": crop,
        "commodity": commodity,
        "market": market,
        "date": str(last["date"].date()),
        "price_tk_kg": round(float(last["price_tk_kg"]), 2),
        "change_7d_pct": change(7),
        "change_30d_pct": change(30),
        "change_365d_pct": change(365),
        "seasonal_index_this_month": float(season_idx.get(last["date"].month, 1.0)),
        "seasonal_index_next_3_months": [float(season_idx.get(m, 1.0)) for m in nxt],
        "note": "Seasonal index = average price in that month / yearly average (from history).",
    }


def search_guidelines(args: dict, ctx: dict) -> dict:
    query = str(args.get("query") or ctx.get("question") or "").strip()
    if not query:
        raise ToolError("query is required")
    crop = None
    try:
        crop = _crop(args, ctx) if (args.get("crop") or ctx.get("crop")) else None
    except ToolError:
        crop = None
    hits = knowledge.search(query, k=3, crop=crop)
    return {"query": query, "results": [{"source": h["source"], "section": h["section"], "text": h["text"]} for h in hits]}


def rank_districts(args: dict, ctx: dict) -> dict:
    crop = _crop(args, ctx)
    metric = str(args.get("metric") or "yield_risk")
    n = max(3, min(int(args.get("n") or 5), 15))
    if metric == "yield_risk":
        preds, info = yield_model.predict_current(crop)
        if preds.empty:
            raise ToolError(info.get("error", "no predictions"))
        cols = ["district", "predicted", "avg_5yr", "change_pct", "risk"]
        return {
            "crop": crop,
            "metric": "predicted yield change vs 5-year average (%)",
            "worst": preds.head(n)[cols].to_dict("records"),
            "best": preds.tail(n).iloc[::-1][cols].to_dict("records"),
        }
    fc = STORE.get_forecast(None, days=7)
    agg = fc.groupby("district").agg(rain_7d=("rain_mm", "sum"), tmax_max=("tmax", "max"), tmin_min=("tmin", "min"))
    col = {"rain": "rain_7d", "heat": "tmax_max", "cold": "tmin_min"}.get(metric, "rain_7d")
    asc = col == "tmin_min"
    ranked = agg.sort_values(col, ascending=asc).round(1).reset_index()
    return {"metric": col, "top": ranked.head(n).to_dict("records")}


def query_weather(args: dict, ctx: dict) -> dict:
    """Aggregate observed weather with the query engine (group by district/division/month, one metric)."""
    from .query_engine import aggregate

    metric = str(args.get("metric") or "rain_mm")
    if metric not in ("tmax", "tmin", "rain_mm", "rh_mean", "et0_mm", "soil_moisture"):
        raise ToolError("metric must be one of tmax, tmin, rain_mm, rh_mean, et0_mm, soil_moisture")
    agg = str(args.get("agg") or ("sum" if metric == "rain_mm" else "mean"))
    if agg not in ("sum", "mean", "min", "max", "count"):
        raise ToolError("agg must be sum, mean, min, max or count")
    group_by = str(args.get("group_by") or "district")
    if group_by not in ("district", "division"):
        raise ToolError("group_by must be district or division")
    filters = {}
    if args.get("division"):
        filters["division"] = args["division"]
    if args.get("district"):
        d = _district(args, ctx)
        filters["district"] = d
    start, end = args.get("start"), args.get("end")
    if not start:
        ref = STORE.ensure_loaded().reference_date
        start, end = str(ref - timedelta(days=int(args.get("days") or 30) - 1)), str(ref)
    df, meta = aggregate("weather", [group_by], {metric: [agg]}, filters=filters, ranges={"date": (start, end)},
                         sort_by=f"{metric}_{agg}", ascending=bool(args.get("ascending", False)), limit=int(args.get("n") or 10))
    return {"period": f"{start} to {end}", "metric": f"{metric} ({agg})", "rows": df.round(2).to_dict("records"),
            "query_ms": meta["ms"]}


def visualize(args: dict, ctx: dict) -> dict:
    """Ask the UI to draw a chart: daily weather series for a district (last 30 days + forecast)."""
    district = _district(args, ctx)
    metric = str(args.get("metric") or "rain_mm")
    if metric not in ("tmax", "tmin", "rain_mm", "rh_mean", "et0_mm", "soil_moisture"):
        raise ToolError("metric must be one of tmax, tmin, rain_mm, rh_mean, et0_mm, soil_moisture")
    return {"chart": {"kind": "weather_series", "district": district, "metric": metric, "days": 30},
            "note": f"Chart of daily {metric} for {district} (last 30 days and 16-day forecast) will be shown."}


TOOLS: dict[str, dict] = {
    "get_weather_forecast": {
        "fn": get_weather_forecast,
        "description": "Weather forecast summary for a district (rain, temperature, humidity, ET0, soil moisture, vs normal).",
        "args": {"district": "district name", "days": "1-16 (default 7)"},
    },
    "get_crop_advisories": {
        "fn": get_crop_advisories,
        "description": "Rule-based farming advisories for a district and crop (heavy rain, heat, cold, disease weather, irrigation, harvest/sowing windows).",
        "args": {"district": "district name", "crop": "crop key"},
    },
    "get_crop_stage": {
        "fn": get_crop_stage,
        "description": "Current growth stage, season dates and the crop calendar (sowing/harvest windows).",
        "args": {"crop": "crop key"},
    },
    "get_yield_outlook": {
        "fn": get_yield_outlook,
        "description": "ML yield prediction for this season vs 5-year average, risk level, main weather drivers, and past yields.",
        "args": {"district": "district name", "crop": "crop key"},
    },
    "get_price_trend": {
        "fn": get_price_trend,
        "description": "Latest market price (Tk/kg), 7/30/365-day change and seasonal pattern — use for sell/store questions.",
        "args": {"crop": "crop key", "market": "optional: National average or a division name"},
    },
    "search_guidelines": {
        "fn": search_guidelines,
        "description": "Search crop guidance notes (calendar, irrigation, fertilizer timing, pests/diseases, varieties, storage).",
        "args": {"query": "short English search query", "crop": "optional crop key"},
    },
    "query_weather": {
        "fn": query_weather,
        "description": "Aggregate observed weather: top/bottom districts or divisions by a metric over a period (query engine).",
        "args": {"metric": "tmax|tmin|rain_mm|rh_mean|et0_mm|soil_moisture", "agg": "sum|mean|min|max",
                 "group_by": "district|division", "division": "optional", "days": "lookback days (default 30)",
                 "start": "optional YYYY-MM-DD", "end": "optional YYYY-MM-DD", "ascending": "true for lowest first", "n": "rows"},
    },
    "visualize": {
        "fn": visualize,
        "description": "Show the farmer a chart of a daily weather metric for a district (recent days + forecast).",
        "args": {"district": "district name", "metric": "tmax|tmin|rain_mm|rh_mean|et0_mm|soil_moisture"},
    },
    "rank_districts": {
        "fn": rank_districts,
        "description": "Rank districts: metric=yield_risk (needs crop) or rain / heat / cold for the next 7 days.",
        "args": {"crop": "crop key", "metric": "yield_risk | rain | heat | cold", "n": "how many (default 5)"},
    },
}


def tool_catalog() -> str:
    lines = []
    for name, spec in TOOLS.items():
        args = ", ".join(f"{k}: {v}" for k, v in spec["args"].items())
        lines.append(f"- {name}({args}) — {spec['description']}")
    return "\n".join(lines)


def run_tool(name: str, args: dict | None, ctx: dict) -> dict:
    if name not in TOOLS:
        raise ToolError(f"Unknown tool '{name}'. Valid tools: {', '.join(TOOLS)}")
    if args is not None and not isinstance(args, dict):
        raise ToolError("args must be a JSON object")
    return TOOLS[name]["fn"](args or {}, ctx)
