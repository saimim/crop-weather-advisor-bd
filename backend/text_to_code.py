"""Natural-language → pandas → answer pipeline (Task B1, B2, B4, B5).

Phase 1  Code generation  – the LLM receives the dataset schema (with descriptions, sample values, ranges),
                            business context, a synonym map, the active filters and the last 5 interactions,
                            and returns pandas code.
Phase 2  Execution        – the code runs in `backend.sandbox` (AST allowlist + restricted namespace + limits).
                            If it fails, the error is sent back to the LLM once for an automatic fix.
Phase 3  Formatting       – the LLM receives the question and the result table and writes a Markdown answer
                            whose first line is a one-sentence chart caption.

Response checks: empty answers, truncated answers (finish_reason == "length") and timeouts are detected and
turned into clear messages instead of crashing the app.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

import pandas as pd

from . import sandbox
from .crop_calendar import season_name_for_date
from .data_store import STORE
from .llm_client import CLIENT, LLMError
from .query_engine import filtered_frame
from .schema import BUSINESS_CONTEXT, SYNONYMS, schema_for_prompt

HISTORY_TURNS = 5
_CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S | re.I)
_SCHEMA_CACHE: dict = {}


@dataclass
class DataAnswer:
    question: str
    lang: str
    markdown: str
    code: str = ""
    result: pd.DataFrame | None = None
    caption: str = ""
    mode: str = "llm"  # llm | error | offline
    model: str | None = None
    retries: int = 0
    errors: list[str] = field(default_factory=list)
    timings: dict = field(default_factory=dict)
    notice: str | None = None

    def to_dict(self) -> dict:
        return {
            "kind": "data",
            "question": self.question,
            "lang": self.lang,
            "markdown": self.markdown,
            "code": self.code,
            "result": self.result.head(200).to_dict("split") if self.result is not None else None,
            "caption": self.caption,
            "mode": self.mode,
            "model": self.model,
            "retries": self.retries,
            "errors": self.errors,
            "timings": self.timings,
            "notice": self.notice,
        }


def frame_from_dict(d: dict | None) -> pd.DataFrame | None:
    if not d:
        return None
    return pd.DataFrame(d["data"], columns=d["columns"])


# ----------------------------------------------------------------------------- prompts
CODE_SYSTEM = """You translate questions about a Bangladesh crop & weather dataset into pandas code.

DATAFRAMES ALREADY LOADED (do not load files): weather, yields, prices
SCHEMA (JSON: column -> type, description, value range or allowed values):
{schema}

BUSINESS CONTEXT: {context}
SYNONYMS (informal word -> column): {synonyms}
TODAY = {today} (last observed weather day, {season}). "This year" = {year}, "last year" = {prev}.
CURRENT SELECTION in the app: district = {district}, crop = {crop}. Use them only if the question names no district/crop.
ACTIVE FILTERS (already applied to the DataFrames): {filters}

RULES
- Reply with ONE ```python code block and nothing else.
- Use only pd, np and the DataFrames weather, yields, prices. No import, no files, no network, no print, no names starting with "_".
- weather includes 16 forecast days: use weather[~weather.is_forecast] for observed/past questions, weather[weather.is_forecast] for forecasts.
- weather.date and prices.date are datetime64: use .dt.year / .dt.month or .between('2025-04-01', '2025-04-30').
- Assign the final answer to `result` as a small DataFrame (at most ~50 rows) with clear column names that include units (e.g. rain_mm_total, tmax_mean_c).
- Sort so the most important row comes first; round numbers to 1-2 decimals.
- District names are English (Bogura, Chattogram, Cumilla, Cox's Bazar, Jashore, Barishal). Translate Bangla names.

EXAMPLES
Q: Which division got the most rain in {prev}?
```python
w = weather[(~weather.is_forecast) & (weather.date.dt.year == {prev})]
result = (w.groupby('division', as_index=False)['rain_mm'].sum()
          .rename(columns={{'rain_mm': 'rain_mm_total'}})
          .sort_values('rain_mm_total', ascending=False).round(1))
```
Q: Monthly mean maximum temperature in Rajshahi district in {prev}
```python
w = weather[(~weather.is_forecast) & (weather.district == 'Rajshahi') & (weather.date.dt.year == {prev})]
result = w.groupby(w.date.dt.month.rename('month'))['tmax'].mean().round(1).reset_index(name='tmax_mean_c')
```"""

ANSWER_SYSTEM = """You are a data analyst for a Bangladesh crop & weather platform. Answer the question using ONLY the RESULT table.
Write in {language}.
Format (Markdown):
Line 1 exactly: CAPTION: <one sentence, max 25 words, describing what the chart of this result shows>
Then a blank line, then one bold sentence that answers the question with the key number(s) and units,
then 2-4 short bullet points with supporting numbers and what they mean for farmers,
{note}
Never invent numbers that are not in RESULT. If RESULT is empty, say that no data matched and suggest how to rephrase."""


def _schema_json() -> str:
    key = (STORE.reference_date, STORE.weather.num_rows if STORE.weather is not None else 0)
    if key not in _SCHEMA_CACHE:
        _SCHEMA_CACHE.clear()
        _SCHEMA_CACHE[key] = schema_for_prompt(STORE)
    return _SCHEMA_CACHE[key]


def _synonym_text() -> str:
    return "; ".join(f"{k} -> {v}" for k, v in SYNONYMS.items())


def extract_code(text: str) -> str:
    m = _CODE_RE.search(text)
    if m:
        return m.group(1).strip()
    stripped = text.strip().strip("`")
    return stripped if "result" in stripped else ""


def build_frames(filters: dict | None) -> dict[str, pd.DataFrame]:
    """The three DataFrames given to generated code, with the global division / year filters applied."""
    f = filters or {}
    div = f.get("divisions") or None
    yr = f.get("years")
    date_range = (f"{yr[0]}-01-01", f"{yr[1]}-12-31") if yr else None
    weather = filtered_frame(
        "weather", {"division": div}, {"date": date_range} if date_range else None, observed_only=False,
        columns=["district", "division", "date", "tmax", "tmin", "rain_mm", "rh_mean", "et0_mm", "soil_moisture", "is_forecast"],
    )
    yields = filtered_frame("yields", {"division": div}, {"year": tuple(yr)} if yr else None,
                            columns=["district", "division", "crop", "year", "area_ha", "yield_t_ha", "production_t"])
    prices = filtered_frame("prices", None, {"date": date_range} if date_range else None,
                            columns=["commodity", "market", "date", "price_tk_kg"])
    return {"weather": weather, "yields": yields, "prices": prices}


def describe_filters(filters: dict | None) -> str:
    f = filters or {}
    parts = []
    if f.get("divisions"):
        parts.append("divisions = " + ", ".join(f["divisions"]))
    if f.get("years"):
        parts.append(f"years {f['years'][0]}–{f['years'][1]}")
    return "; ".join(parts) or "none (all data)"


def _history_messages(history: list[dict] | None) -> list[dict]:
    """Last 5 interactions as prior turns, so follow-up questions ("and in Khulna?") keep their context."""
    msgs = []
    for h in (history or [])[-HISTORY_TURNS:]:
        q = h.get("question", "")
        if h.get("code"):
            msgs.append({"role": "user", "content": f"Q: {q}"})
            msgs.append({"role": "assistant", "content": f"```python\n{h['code']}\n```"})
        elif h.get("markdown"):
            msgs.append({"role": "user", "content": f"Q: {q}"})
            msgs.append({"role": "assistant", "content": "(advisor answer) " + h["markdown"][:400]})
    return msgs


# ----------------------------------------------------------------------------- pipeline
def phase1_code(question: str, ctx: dict, history: list[dict] | None, feedback: list[dict] | None = None):
    ref = STORE.reference_date
    system = CODE_SYSTEM.format(
        schema=_schema_json(), context=BUSINESS_CONTEXT, synonyms=_synonym_text(), today=ref.isoformat(),
        season=season_name_for_date(ref, "en"), year=ref.year, prev=ref.year - 1,
        district=ctx.get("district"), crop=ctx.get("crop"), filters=describe_filters(ctx.get("filters")),
    )
    messages = [{"role": "system", "content": system}, *_history_messages(history),
                {"role": "user", "content": f"Q: {question}"}, *(feedback or [])]
    res = CLIENT.chat(messages, temperature=0, max_tokens=700)
    if res.truncated and "```" in res.text and res.text.count("```") < 2:
        res = CLIENT.chat(messages, temperature=0, max_tokens=1400)  # cut off mid-code: one retry with more room
    return extract_code(res.text), res


def phase3_answer(question: str, result: pd.DataFrame, lang: str, history: list[dict] | None):
    parts = STORE.synthetic_parts()
    note = (
        f"then one final line starting with 'Note:' saying that {', '.join(parts)} are demo data if the answer uses them."
        if parts else "and nothing else."
    )
    system = ANSWER_SYSTEM.format(language="Bangla (বাংলা script)" if lang == "bn" else "English", note=note)
    table = result.head(60).to_csv(index=False)
    prior = ""
    if history:
        prior = "Earlier in this conversation: " + " | ".join(h.get("question", "") for h in history[-HISTORY_TURNS:]) + "\n"
    user = f"{prior}Question: {question}\n\nRESULT ({len(result)} rows, CSV):\n{table}"
    res = CLIENT.chat([{"role": "system", "content": system}, {"role": "user", "content": user}], max_tokens=900)
    return res


def split_caption(markdown: str) -> tuple[str, str]:
    m = re.match(r"\s*\**CAPTION\**\s*[:：]\s*(.+?)\s*(?:\n|$)", markdown, flags=re.I)
    if not m:
        return "", markdown.strip()
    return m.group(1).strip().strip("*"), markdown[m.end():].strip()


def ask_data(question: str, ctx: dict, lang: str = "en", history: list[dict] | None = None) -> DataAnswer:
    """Run the 3-phase pipeline. Never raises: problems are returned as a readable answer."""
    STORE.ensure_loaded()
    question = (question or "").strip()
    ans = DataAnswer(question=question, lang=lang, markdown="")
    ok, reason = CLIENT.is_configured()
    if not ok:
        ans.mode, ans.notice = "offline", reason
        ans.markdown = (
            "ডেটা প্রশ্নের জন্য এআই মডেল প্রয়োজন। .env ফাইলে OPENROUTER_API_KEY যোগ করুন, অথবা 'কৃষি পরামর্শক' মোড ব্যবহার করুন।"
            if lang == "bn" else
            "Data questions need the AI model. Add OPENROUTER_API_KEY in .env, or use the Farm advisor mode (works offline)."
        )
        return ans

    frames = build_frames(ctx.get("filters"))
    t_all = time.perf_counter()
    feedback: list[dict] = []
    for attempt in range(2):  # first try + one automatic correction
        try:
            t0 = time.perf_counter()
            code, res = phase1_code(question, ctx, history, feedback)
            ans.timings[f"codegen_{attempt + 1}_s"] = round(time.perf_counter() - t0, 2)
            ans.model = res.model
        except LLMError as exc:
            ans.mode, ans.markdown = "error", _llm_error_text(exc, lang)
            ans.errors.append(str(exc))
            return ans
        ans.code = code
        if not code:
            err = "The reply did not contain a python code block"
        else:
            try:
                t0 = time.perf_counter()
                result, info = sandbox.run(code, frames)
                ans.timings["exec_ms"] = info["exec_ms"]
                ans.result = result
                break
            except sandbox.SandboxError as exc:
                err = str(exc)
        ans.errors.append(err)
        if attempt == 0:
            ans.retries = 1
            feedback = [
                {"role": "assistant", "content": f"```python\n{code}\n```" if code else res.text[:1500]},
                {"role": "user", "content": f"That code failed: {err}\nFix it. Reply with one ```python block only."},
            ]
    if ans.result is None:
        ans.mode = "error"
        ans.markdown = (
            f"দুঃখিত, প্রশ্নটির জন্য সঠিক কোড তৈরি করা যায়নি ({ans.errors[-1]})। প্রশ্নটি অন্যভাবে লিখে দেখুন।"
            if lang == "bn" else
            f"Sorry — I could not produce working code for this question ({ans.errors[-1]}). Try rephrasing it."
        )
        return ans

    try:
        t0 = time.perf_counter()
        res = phase3_answer(question, ans.result, lang, history)
        ans.timings["answer_s"] = round(time.perf_counter() - t0, 2)
        ans.caption, ans.markdown = split_caption(res.text)
        if res.truncated:
            ans.markdown += "\n\n_(The answer was cut short because the model reached its length limit.)_"
            ans.notice = "Answer truncated (finish_reason = length)"
    except LLMError as exc:
        ans.markdown = _llm_error_text(exc, lang) + "\n\n" + _table_fallback(ans.result, lang)
        ans.errors.append(str(exc))
    if not ans.caption:
        ans.caption = _auto_caption(ans.result, question)
    ans.timings["total_s"] = round(time.perf_counter() - t_all, 2)
    return ans


def _llm_error_text(exc: Exception, lang: str) -> str:
    msg = str(exc)
    if "timeout" in msg.lower():
        return "এআই মডেল সময়মতো উত্তর দেয়নি। একটু পরে আবার চেষ্টা করুন।" if lang == "bn" else \
            "The AI model did not answer in time (timeout). Please try again in a moment."
    if "429" in msg:
        return "বিনামূল্যের মডেলের সীমা পূর্ণ হয়েছে; এক মিনিট পরে চেষ্টা করুন।" if lang == "bn" else \
            "The free model is rate-limited right now (HTTP 429). Please wait a minute and retry."
    return ("এআই মডেল পাওয়া যায়নি: " if lang == "bn" else "AI model unavailable: ") + msg[:200]


def _table_fallback(df: pd.DataFrame, lang: str) -> str:
    """Markdown table without the optional `tabulate` dependency."""
    head = "ফলাফল:" if lang == "bn" else "Result:"
    d = df.head(15).astype(str)
    lines = ["| " + " | ".join(d.columns) + " |", "|" + "---|" * len(d.columns)]
    lines += ["| " + " | ".join(row) + " |" for row in d.to_numpy().tolist()]
    return head + "\n\n" + "\n".join(lines)


def _auto_caption(df: pd.DataFrame | None, question: str) -> str:
    if df is None or df.empty:
        return ""
    return f"Result for: {question[:120]}"


def plan_json(answer: DataAnswer) -> str:
    return json.dumps(answer.to_dict(), ensure_ascii=False, default=str)
