"""Preset analytical insights (Task B3): curated aggregations + LLM narrative.

Three presets, each computed with the query engine on the active filters, then explained by the LLM:

* overview  – Dataset overview: size, coverage, summary statistics, top/bottom 5 districts.
* trend     – Trend & comparison: monthly rainfall and temperature this year vs last year, by division.
* anomaly   – Anomaly & outlier report: districts whose last 30 days deviate from the long-term normal
              (z-score), plus extreme-rain days found with the IQR rule.

If the LLM is unavailable, a rule-based narrative is written from the same numbers.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np
import pandas as pd

from .data_store import STORE
from .llm_client import CLIENT, LLMError
from .quality import iqr_outliers
from .query_engine import aggregate, filtered_frame
from .text_to_code import describe_filters, split_caption

INSIGHTS = {
    "overview": {"label_en": "Dataset overview", "label_bn": "ডেটার সারাংশ"},
    "trend": {"label_en": "Trend & comparison", "label_bn": "প্রবণতা ও তুলনা"},
    "anomaly": {"label_en": "Anomaly report", "label_bn": "অস্বাভাবিকতা রিপোর্ট"},
}


@dataclass
class Insight:
    key: str
    markdown: str
    table: pd.DataFrame
    chart: dict  # {"type": "bar"|"line", "x": col, "y": [cols], "color": col|None}
    caption: str = ""
    mode: str = "llm"
    model: str | None = None
    facts: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "kind": "insight", "question": INSIGHTS[self.key]["label_en"], "markdown": self.markdown,
            "result": self.table.head(200).to_dict("split"), "chart": self.chart, "caption": self.caption,
            "mode": self.mode, "model": self.model, "timings": self.timings, "code": "",
        }


def _ranges(filters: dict | None) -> dict | None:
    yr = (filters or {}).get("years")
    return {"date": (f"{yr[0]}-01-01", f"{yr[1]}-12-31")} if yr else None


def _divs(filters: dict | None):
    return {"division": (filters or {}).get("divisions") or None}


def compute_overview(filters: dict | None) -> tuple[pd.DataFrame, dict, dict]:
    ref = STORE.reference_date
    last365 = (str(ref - timedelta(days=364)), str(ref))
    stats, m1 = aggregate("weather", None, {c: ["mean", "min", "max"] for c in ["tmax", "tmin", "rain_mm", "rh_mean"]},
                          filters=_divs(filters), ranges=_ranges(filters))
    per_d, m2 = aggregate("weather", ["district", "division"], {"rain_mm": ["sum"], "tmax": ["mean"]},
                          filters=_divs(filters), ranges={"date": last365})
    per_d = per_d.rename(columns={"rain_mm_sum": "rain_mm_365d", "tmax_mean": "tmax_mean_c"}).round(1)
    wet = per_d.nlargest(5, "rain_mm_365d")
    dry = per_d.nsmallest(5, "rain_mm_365d")
    hot = per_d.nlargest(5, "tmax_mean_c")
    table = pd.concat([wet.assign(group="wettest 5"), dry.assign(group="driest 5")], ignore_index=True)
    facts = {
        "rows": int(STORE.weather.num_rows), "districts": int(per_d["district"].nunique()),
        "period": f"{STORE.weather['date'][0]} to {ref}", "summary_stats": stats.round(2).to_dict("records")[0],
        "wettest_last_365d": wet[["district", "rain_mm_365d"]].to_dict("records"),
        "driest_last_365d": dry[["district", "rain_mm_365d"]].to_dict("records"),
        "hottest_mean_tmax_last_365d": hot[["district", "tmax_mean_c"]].to_dict("records"),
        "query_ms": [m1["ms"], m2["ms"]],
    }
    chart = {"type": "bar", "x": "district", "y": ["rain_mm_365d"], "color": "group"}
    return table, facts, chart


def compute_trend(filters: dict | None) -> tuple[pd.DataFrame, dict, dict]:
    ref = STORE.reference_date
    w = filtered_frame("weather", _divs(filters), {"date": (f"{ref.year - 1}-01-01", str(ref))},
                       columns=["division", "date", "rain_mm", "tmax"])
    w["year"] = w["date"].dt.year
    w["month"] = w["date"].dt.month
    upto = ref.month
    monthly = (w[w["month"] <= upto].groupby(["year", "month"], as_index=False)
               .agg(rain_mm=("rain_mm", "mean"), tmax_c=("tmax", "mean")))
    monthly["rain_mm"] = monthly["rain_mm"] * 30.4  # mean district monthly total (mm/month)
    monthly = monthly.round(1)
    by_div = (w[w["month"] <= upto].groupby(["division", "year"], as_index=False)["rain_mm"].sum()
              .pivot(index="division", columns="year", values="rain_mm"))
    n_d = w.groupby("division")["date"].count() / w.groupby("division")["date"].nunique()  # districts per division
    by_div = (by_div.div(n_d, axis=0)).round(0).reset_index()
    by_div.columns = [str(c) for c in by_div.columns]
    prev, cur = str(ref.year - 1), str(ref.year)
    if prev in by_div and cur in by_div:
        by_div["change_pct"] = ((by_div[cur] / by_div[prev] - 1) * 100).round(1)
    table = monthly.copy()
    table["year"] = table["year"].astype(str)
    facts = {
        "comparison": f"Jan–{ref:%b} {ref.year} vs Jan–{ref:%b} {ref.year - 1}",
        "monthly_mean_per_district": monthly.to_dict("records"),
        "rain_per_district_by_division_mm": by_div.to_dict("records"),
    }
    chart = {"type": "line", "x": "month", "y": ["rain_mm"], "color": "year"}
    return table, facts, chart


def compute_anomaly(filters: dict | None) -> tuple[pd.DataFrame, dict, dict]:
    ref = STORE.reference_date
    w = filtered_frame("weather", _divs(filters), None, columns=["district", "date", "rain_mm", "tmax", "tmin"])
    w["doy"] = w["date"].dt.dayofyear
    end_doy = pd.Timestamp(ref).dayofyear
    start_doy = end_doy - 29
    in_win = w["doy"].between(start_doy, end_doy) if start_doy > 0 else (w["doy"] >= start_doy + 365) | (w["doy"] <= end_doy)
    w["season_year"] = w["date"].dt.year
    win = w[in_win]
    yearly = win.groupby(["district", "season_year"]).agg(rain=("rain_mm", "sum"), tmax=("tmax", "mean"), tmin=("tmin", "mean"))
    cur_year = ref.year
    cur = yearly.xs(cur_year, level="season_year") if cur_year in yearly.index.get_level_values(1) else None
    past = yearly[yearly.index.get_level_values(1) < cur_year].groupby(level=0).agg(["mean", "std"])
    rows = []
    if cur is not None:
        for d in cur.index:
            if d not in past.index:
                continue
            r = {"district": d}
            for v in ("rain", "tmax", "tmin"):
                mu, sd = past.loc[d, (v, "mean")], past.loc[d, (v, "std")] or np.nan
                r[f"{v}_30d"] = round(float(cur.loc[d, v]), 1)
                r[f"{v}_normal"] = round(float(mu), 1)
                r[f"{v}_z"] = round(float((cur.loc[d, v] - mu) / sd), 2) if sd and not np.isnan(sd) else 0.0
            rows.append(r)
    z = pd.DataFrame(rows)
    flagged = z[(z[["rain_z", "tmax_z", "tmin_z"]].abs() >= 2).any(axis=1)] if not z.empty else z
    z["max_abs_z"] = z[["rain_z", "tmax_z", "tmin_z"]].abs().max(axis=1) if not z.empty else []
    table = z.sort_values("max_abs_z", ascending=False).head(12) if not z.empty else z
    recent = w[w["date"] >= pd.Timestamp(ref - timedelta(days=89))]
    n_out, lo, hi = iqr_outliers(w[w["rain_mm"] > 0]["rain_mm"])
    extreme = recent[recent["rain_mm"] > hi].sort_values("rain_mm", ascending=False).head(8)
    facts = {
        "window": f"last 30 days to {ref} vs same 30 days in earlier years (z-score, |z| >= 2 flagged)",
        "flagged_districts": flagged.to_dict("records")[:12],
        "most_unusual": table.head(8).to_dict("records"),
        "extreme_rain_days_last_90d": [
            {"district": r.district, "date": str(r.date.date()), "rain_mm": r.rain_mm} for r in extreme.itertuples()
        ],
        "iqr_rule_rain_upper_bound_mm": round(hi, 1),
    }
    chart = {"type": "bar", "x": "district", "y": ["tmax_z", "tmin_z", "rain_z"], "color": None}
    return table, facts, chart


COMPUTE = {"overview": compute_overview, "trend": compute_trend, "anomaly": compute_anomaly}

INSIGHT_SYSTEM = """You are an agricultural data analyst for Bangladesh. Write an insight report from the FACTS only.
Write in {language}. Markdown format:
Line 1 exactly: CAPTION: <one sentence (max 25 words) describing the chart>
Then a blank line, a bold headline sentence, then 3-6 bullet points with concrete numbers,
then a short "What it means for farmers" paragraph. Never invent numbers. {extra}"""

EXTRA = {
    "overview": "Cover data size/coverage, typical conditions, and the wettest/driest/hottest districts.",
    "trend": "Compare this year with last year month by month and by division; say whether it is wetter/drier/hotter.",
    "anomaly": "Explain each flagged district in plain farming terms (what the deviation means and the risk). z-scores: |z|>=2 is unusual.",
}


def run_insight(key: str, filters: dict | None, lang: str = "en") -> Insight:
    STORE.ensure_loaded()
    t0 = time.perf_counter()
    table, facts, chart = COMPUTE[key](filters)
    facts["filters"] = describe_filters(filters)
    ins = Insight(key, "", table, chart, facts=facts, timings={"compute_s": round(time.perf_counter() - t0, 2)})
    ok, reason = CLIENT.is_configured()
    if ok:
        try:
            system = INSIGHT_SYSTEM.format(language="Bangla (বাংলা script)" if lang == "bn" else "English", extra=EXTRA[key])
            import json

            t1 = time.perf_counter()
            res = CLIENT.chat([{"role": "system", "content": system},
                               {"role": "user", "content": "FACTS:\n" + json.dumps(facts, ensure_ascii=False, default=str)[:9000]}],
                              max_tokens=1100)
            ins.timings["narrative_s"] = round(time.perf_counter() - t1, 2)
            ins.caption, ins.markdown = split_caption(res.text)
            ins.model = res.model
            if res.truncated:
                ins.markdown += "\n\n_(Shortened: the model reached its length limit.)_"
            return ins
        except LLMError as exc:
            reason = f"AI unavailable ({exc}); rule-based summary shown."
    ins.mode = "offline"
    ins.markdown = _offline_text(key, facts, lang) + f"\n\n_{reason}_"
    ins.caption = {"overview": "Wettest and driest districts over the last 365 days.",
                   "trend": "Mean monthly rainfall per district: this year vs last year.",
                   "anomaly": "Districts whose last 30 days deviate most from normal (z-scores)."}[key]
    return ins


def _offline_text(key: str, f: dict, lang: str) -> str:
    if key == "overview":
        s = f["summary_stats"]
        return (f"**{f['rows']:,} daily rows for {f['districts']} districts ({f['period']}).**\n"
                f"- Mean max temperature {s['tmax_mean']:.1f} °C (range {s['tmax_min']:.1f}–{s['tmax_max']:.1f} °C)\n"
                f"- Wettest last 365 days: " + ", ".join(f"{r['district']} {r['rain_mm_365d']:.0f} mm" for r in f["wettest_last_365d"][:3]) + "\n"
                "- Driest: " + ", ".join(f"{r['district']} {r['rain_mm_365d']:.0f} mm" for r in f["driest_last_365d"][:3]))
    if key == "trend":
        return f"**{f['comparison']}** — see the monthly chart; values are mean monthly rainfall per district."
    flagged = f["flagged_districts"]
    if not flagged:
        return "**No district deviates strongly (|z| ≥ 2) from its normal in the last 30 days.**"
    return "**Unusual districts in the last 30 days:**\n" + "\n".join(
        f"- {r['district']}: rain {r['rain_30d']} mm (normal {r['rain_normal']}, z {r['rain_z']}), "
        f"max temp z {r['tmax_z']}, min temp z {r['tmin_z']}" for r in flagged[:8])
