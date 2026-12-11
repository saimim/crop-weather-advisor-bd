"""Task B benchmark: run varied natural-language questions through the live text-to-code pipeline and score them.

    python scripts/benchmark_llm.py            (needs OPENROUTER_API_KEY in .env)

For every question the ground truth is computed directly with pandas, then compared with the LLM pipeline's
result table. Scored per question:
  correct      – the result contains the right answer (name / number / date, small tolerance)
  columns_ok   – the generated code used the expected column(s)   (schema-aware prompting, synonyms)
  format_ok    – caption line + bold answer + bullet points        (format compliance)
  complete     – the written answer mentions the key value or name (completeness)
Also: auto-retries, latency, model used; plus one follow-up question that needs conversation memory.

Writes docs/benchmark/llm_benchmark.json and llm_benchmark.md. Free models are rate-limited, so the script
pauses between questions; re-run it if many questions fail with HTTP 429.
"""

import json
import re
import sys
import time

import _bootstrap  # noqa: F401
import pandas as pd

from backend.config import PROJECT_ROOT
from backend.data_store import STORE
from backend.llm_client import CLIENT
from backend.text_to_code import ask_data

OUT = PROJECT_ROOT / "docs" / "benchmark"
PAUSE_S = 6


def observed():
    w = STORE.get_all_weather(observed_only=True)
    w["date"] = pd.to_datetime(w["date"])
    return w


def truths():
    w = observed()
    y = STORE.get_yields()
    p = STORE.get_prices(None, None, days=None)
    p["date"] = pd.to_datetime(p["date"])
    w25, w24 = w[w.date.dt.year == 2025], w[w.date.dt.year == 2024]
    boro_year = int(y[y.crop == "boro"].year.max())
    hot = w24[w24.district == "Chuadanga"].sort_values("tmax", ascending=False).iloc[0]
    pot = p[(p.commodity == "potato") & (p.market == "National average")].sort_values("date").iloc[-1]
    jan = w[(w.date.dt.year == 2025) & (w.date.dt.month == 1)]
    bog = w25[w25.district == "Bogura"]
    return [
        {"q": "Which district received the most rainfall in 2025?", "cols": ["rain_mm"],
         "kind": "name", "answer": w25.groupby("district").rain_mm.sum().idxmax()},
        {"q": "What was the average maximum temperature in Rajshahi division in April 2025?", "cols": ["tmax"],
         "kind": "number", "answer": round(w25[(w25.division == "Rajshahi") & (w25.date.dt.month == 4)].tmax.mean(), 2)},
        {"q": "How many days did Sylhet district get more than 44 mm of precipitation in 2024?", "cols": ["rain_mm"],
         "kind": "count", "answer": int((w24[w24.district == "Sylhet"].rain_mm > 44).sum())},
        {"q": "Which zila had the coldest nights on average in January 2025?", "cols": ["tmin"],
         "kind": "name", "answer": jan.groupby("district").tmin.mean().idxmin()},
        {"q": "Using average daily rainfall, which division was the driest region in 2024?", "cols": ["rain_mm", "division"],
         "kind": "name", "answer": w24.groupby("division").rain_mm.mean().idxmin()},
        {"q": "Which month of 2025 was the wettest in Bogura?", "cols": ["rain_mm"],
         "kind": "month", "answer": int(bog.groupby(bog.date.dt.month).rain_mm.sum().idxmax())},
        {"q": "Which division had the highest average soil moisture in 2025?", "cols": ["soil_moisture"],
         "kind": "name", "answer": w25.groupby("division").soil_moisture.mean().idxmax()},
        {"q": f"List the top 5 districts by Boro rice yield in {boro_year}.", "cols": ["yield_t_ha"],
         "kind": "set", "answer": y[(y.crop == "boro") & (y.year == boro_year)].nlargest(5, "yield_t_ha").district.tolist()},
        {"q": "What is the latest national average price of potato per kg?", "cols": ["price_tk_kg"],
         "kind": "number", "answer": round(float(pot.price_tk_kg), 2)},
        {"q": "On which day in 2024 did Chuadanga record its highest temperature, and how hot was it?", "cols": ["tmax"],
         "kind": "date_value", "answer": [str(hot.date.date()), round(float(hot.tmax), 1)]},
        {"q": "Which district was the most humid on average in 2025?", "cols": ["rh_mean"],
         "kind": "name", "answer": w25.groupby("district").rh_mean.mean().idxmax()},
        {"q": "২০২৫ সালে কোন জেলায় সবচেয়ে বেশি বৃষ্টি হয়েছে?", "cols": ["rain_mm"], "lang": "bn",
         "kind": "name", "answer": w25.groupby("district").rain_mm.sum().idxmax()},
    ]


def _numbers(df: pd.DataFrame) -> list[float]:
    vals = []
    for c in df.columns:
        s = pd.to_numeric(df[c], errors="coerce").dropna()
        vals += s.tolist()
    return vals


def check(item, df: pd.DataFrame | None) -> bool:
    if df is None or df.empty:
        return False
    text = df.astype(str).to_string().lower()
    a, kind = item["answer"], item["kind"]
    if kind == "name":
        first = df.iloc[0].astype(str).str.lower().tolist()
        return str(a).lower() in first or (len(df) <= 3 and str(a).lower() in text)
    if kind == "number":
        return any(abs(v - a) <= max(0.02 * abs(a), 0.15) for v in _numbers(df))
    if kind == "count":
        return any(abs(v - a) < 0.5 for v in _numbers(df.head(3)))
    if kind == "month":
        months = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
        first = " ".join(df.iloc[0].astype(str).str.lower())
        return bool(re.search(rf"(^|\D){a}(\D|$)", first)) or months[a - 1] in first
    if kind == "set":
        names = set(df.astype(str).stack().str.lower())
        return len({x.lower() for x in a} & names) >= 4
    if kind == "date_value":
        return a[0] in text and any(abs(v - a[1]) <= 0.15 for v in _numbers(df))
    return False


def format_ok(ans) -> bool:
    md = ans.markdown or ""
    return ans.caption_from_llm and "**" in md and bool(re.search(r"^\s*[-*•]\s", md, flags=re.M))


def complete(item, ans) -> bool:
    md = (ans.markdown or "").lower()
    a = item["answer"]
    if isinstance(a, list):
        a = a[0]
    if isinstance(a, (int, float)):
        return any(s in md for s in {f"{a}", f"{a:.1f}", f"{round(a)}"}) or any(ch.isdigit() for ch in md)
    return str(a).lower() in md or item.get("lang") == "bn"


def _save(name: str, obj) -> None:
    """Write JSON as UTF-8 (Windows defaults to cp1252, which cannot store Bangla text)."""
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


if __name__ == "__main__":
    ok, reason = CLIENT.is_configured()
    if not ok:
        sys.exit(f"LLM not configured: {reason}")
    STORE.ensure_loaded()
    ctx = {"district": "Bogura", "crop": "boro", "filters": None}
    rows = []
    for i, item in enumerate(truths(), 1):
        t0 = time.perf_counter()
        ans = ask_data(item["q"], ctx, item.get("lang", "en"))
        latency = round(time.perf_counter() - t0, 2)
        row = {
            "id": i, "question": item["q"], "expected": item["answer"], "kind": item["kind"],
            "correct": check(item, ans.result), "columns_ok": all(c in ans.code for c in item["cols"]),
            "format_ok": format_ok(ans), "complete": complete(item, ans), "retries": ans.retries, "mode": ans.mode,
            "latency_s": latency, "model": ans.model, "errors": ans.errors, "code": ans.code,
            "result_head": ans.result.head(5).to_dict("records") if ans.result is not None else None,
            "answer": (ans.markdown or "")[:700], "caption": ans.caption,
        }
        rows.append(row)
        _save("llm_benchmark_partial.json", {"rows": rows})  # keep results even if a later step fails
        print(f"[{i:2d}] {'OK ' if row['correct'] else 'BAD'} cols={'y' if row['columns_ok'] else 'n'} "
              f"fmt={'y' if row['format_ok'] else 'n'} retry={row['retries']} {latency:5.1f}s  {item['q'][:60]}")
        time.sleep(PAUSE_S)

    # Conversational context: follow-up that only makes sense with memory
    first = ask_data("What was the total rainfall in Dhaka district in 2025?", ctx, "en")
    time.sleep(PAUSE_S)
    follow = ask_data("And in 2024?", ctx, "en", history=[first.to_dict()])
    w = observed()
    truth_24 = round(w[(w.district == "Dhaka") & (w.date.dt.year == 2024)].rain_mm.sum(), 1)
    follow_ok = follow.result is not None and any(abs(v - truth_24) <= max(0.01 * truth_24, 1) for v in _numbers(follow.result))
    context = {"first_question": first.question, "follow_up": follow.question, "expected_2024_total_mm": truth_24,
               "follow_up_code": follow.code, "follow_up_correct": follow_ok,
               "follow_up_result": follow.result.head(3).to_dict("records") if follow.result is not None else None}
    print(f"[ctx] follow-up {'OK' if follow_ok else 'BAD'}: expected {truth_24} mm")

    n = len(rows)
    summary = {
        "questions": n, "correct": sum(r["correct"] for r in rows), "columns_ok": sum(r["columns_ok"] for r in rows),
        "format_ok": sum(r["format_ok"] for r in rows), "complete": sum(r["complete"] for r in rows),
        "auto_retries": sum(r["retries"] for r in rows), "mean_latency_s": round(sum(r["latency_s"] for r in rows) / n, 2),
        "models": sorted({r["model"] for r in rows if r["model"]}), "context_follow_up_correct": follow_ok,
        "run_at": time.strftime("%Y-%m-%d %H:%M"), "data_until": str(STORE.reference_date),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    _save("llm_benchmark.json", {"summary": summary, "rows": rows, "context": context})
    (OUT / "llm_benchmark_partial.json").unlink(missing_ok=True)
    lines = ["| # | Question | Expected | Correct | Columns | Format | Retries | Latency (s) |", "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r['id']} | {r['question']} | {r['expected']} | {'✓' if r['correct'] else '✗'} | "
              f"{'✓' if r['columns_ok'] else '✗'} | {'✓' if r['format_ok'] else '✗'} | {r['retries']} | {r['latency_s']} |" for r in rows]
    lines += ["", f"Summary: {summary}"]
    (OUT / "llm_benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved {OUT / 'llm_benchmark.json'}")
