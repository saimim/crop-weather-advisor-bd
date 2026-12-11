"""Farm-advisor pipeline (Task D4: multi-turn reasoning agent).

Preset path :  preset button -> fixed tool set (facts) -> advisor LLM writes the answer
Question path: question -> ReAct agent loop (thought -> tool call -> observation, up to 5 steps; tools include
               query_weather and visualize) -> advisor LLM writes the answer from the observations

Every step degrades gracefully: if the LLM is not configured or fails, a keyword router and a
rule-based Markdown template produce the answer, so the app is always usable.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime

from .crop_calendar import get_stage, season_name_for_date
from .data_store import STORE
from .districts import (
    BN_DIGITS,
    CROPS,
    crop_label,
    district_label,
    find_crops_in_text,
    find_districts_in_text,
)
from .llm_client import CLIENT, LLMError
from .tools import ToolError, run_tool, tool_catalog

BN_RE = re.compile(r"[ঀ-৿]")

PRESETS: dict[str, dict] = {
    "weekly": {
        "label_en": "Weekly farm brief",
        "label_bn": "সাপ্তাহিক পরামর্শ",
        "icon": "calendar-week",
        "calls": [
            ("get_crop_stage", {}),
            ("get_weather_forecast", {"days": 7}),
            ("get_crop_advisories", {}),
            ("get_yield_outlook", {}),
            ("get_price_trend", {}),
        ],
        "ask_en": "Give me this week's farm brief for my crop: weather, risks and what to do.",
        "ask_bn": "আমার ফসলের জন্য এই সপ্তাহের পরামর্শ দিন: আবহাওয়া, ঝুঁকি ও করণীয়।",
    },
    "sowing": {
        "label_en": "Sowing / planting",
        "label_bn": "বপন / রোপণ",
        "icon": "seedling",
        "calls": [
            ("get_crop_stage", {}),
            ("get_weather_forecast", {"days": 16}),
            ("get_crop_advisories", {}),
            ("search_guidelines", {"query": "sowing time seedbed transplanting variety"}),
        ],
        "ask_en": "When and how should I sow or plant this crop, given the forecast?",
        "ask_bn": "পূর্বাভাস অনুযায়ী এই ফসল কখন ও কীভাবে বপন বা রোপণ করব?",
    },
    "irrigation": {
        "label_en": "Irrigation",
        "label_bn": "সেচ",
        "icon": "droplet",
        "calls": [
            ("get_crop_stage", {}),
            ("get_weather_forecast", {"days": 7}),
            ("get_crop_advisories", {}),
            ("search_guidelines", {"query": "irrigation water stage"}),
        ],
        "ask_en": "Do I need to irrigate this week? How much and when?",
        "ask_bn": "এই সপ্তাহে কি সেচ দিতে হবে? কখন ও কতটা?",
    },
    "pest": {
        "label_en": "Pests & diseases",
        "label_bn": "রোগ ও পোকা",
        "icon": "bug",
        "calls": [
            ("get_crop_stage", {}),
            ("get_weather_forecast", {"days": 7}),
            ("get_crop_advisories", {}),
            ("search_guidelines", {"query": "pests diseases symptoms monitoring"}),
        ],
        "ask_en": "Which pests or diseases should I watch for now, given the weather?",
        "ask_bn": "আবহাওয়া অনুযায়ী এখন কোন রোগ বা পোকার দিকে নজর রাখব?",
    },
    "market": {
        "label_en": "Sell or store?",
        "label_bn": "বিক্রি না সংরক্ষণ?",
        "icon": "coins",
        "calls": [
            ("get_price_trend", {}),
            ("get_yield_outlook", {}),
            ("search_guidelines", {"query": "sell or store seasonal price storage"}),
        ],
        "ask_en": "Should I sell my harvest now or store it? Explain with prices.",
        "ask_bn": "এখন ফসল বিক্রি করব না সংরক্ষণ করব? দামের তথ্য দিয়ে বলুন।",
    },
}

EXAMPLE_QUESTIONS = {
    "bn": [
        "আগামী এক সপ্তাহে বগুড়ায় বৃষ্টি হবে কি? বোরো বীজতলায় কী করব?",
        "রংপুরে আলুর নাবি ধসা রোগের ঝুঁকি আছে কি?",
        "এ বছর দিনাজপুরে গমের ফলন কেমন হতে পারে?",
        "কোন জেলাগুলোতে বোরো ধানের ফলনের ঝুঁকি সবচেয়ে বেশি?",
    ],
    "en": [
        "Will it rain in Bogura this week? What should I do with my Boro seedbed?",
        "Is there late blight risk for potato in Rangpur?",
        "What wheat yield can Dinajpur expect this season?",
        "Which districts have the highest Boro yield risk?",
    ],
}


@dataclass
class AdvisorResponse:
    markdown: str
    mode: str  # "llm" or "offline"
    question: str
    district: str
    crop: str
    lang: str
    preset: str | None = None
    model: str | None = None
    tools_used: list[str] = field(default_factory=list)
    timings: dict = field(default_factory=dict)
    notice: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M"))
    trace: list[dict] = field(default_factory=list)  # ReAct reasoning chain for the debug panel
    chart: dict | None = None  # chart requested by the agent's `visualize` tool
    kind: str = "advisor"

    def to_dict(self) -> dict:
        return asdict(self)


# ----------------------------------------------------------------------------- helpers
def _ctx(district: str, crop: str, lang: str, question: str = "") -> dict:
    return {"district": district, "crop": crop, "lang": lang, "question": question}


def parse_json(text: str) -> dict:
    """Extract the first JSON object from an LLM reply (handles ```json fences and extra prose)."""
    text = re.sub(r"```(?:json)?", "", text).strip()
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object found")
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start : i + 1])
    raise ValueError("unbalanced JSON")


def _run_calls(calls: list[tuple[str, dict]], ctx: dict) -> tuple[dict, list[str], list[str]]:
    facts: dict = {}
    used: list[str] = []
    errors: list[str] = []
    for name, args in calls:
        try:
            result = run_tool(name, args, ctx)
            key = name if name not in facts else f"{name}_{len(facts)}"
            facts[key] = result
            used.append(name)
        except ToolError as exc:
            errors.append(f"{name}: {exc}")
        except Exception as exc:  # a tool bug must not kill the answer
            errors.append(f"{name}: internal error {exc.__class__.__name__}: {exc}")
    return facts, used, errors


def _compact(facts: dict, max_chars: int = 9000) -> str:
    def trim(obj):
        if isinstance(obj, dict):
            return {k: trim(v) for k, v in obj.items() if k not in ("evidence",)}
        if isinstance(obj, list):
            return [trim(v) for v in obj[:10]]
        if isinstance(obj, float):
            return round(obj, 2)
        if isinstance(obj, str) and len(obj) > 900:
            return obj[:900] + "…"
        return obj

    s = json.dumps(trim(facts), ensure_ascii=False, default=str)
    return s if len(s) <= max_chars else s[:max_chars] + "…"


def _rice_in_field() -> str:
    ref = STORE.ensure_loaded().reference_date
    for c in ("boro", "aman", "aus"):
        if get_stage(c, ref):
            return c
    return "boro"


# ----------------------------------------------------------------------------- offline router
def keyword_route(question: str, district: str, crop: str) -> dict:
    """Offline router: detects districts/crops and intent from keywords (English + Bangla)."""
    q = question.lower()
    dists = find_districts_in_text(question)
    crops = find_crops_in_text(question)
    if not crops and ("ধান" in question or "rice" in q or "paddy" in q):
        crops = [_rice_in_field()]
    d = dists[0] if dists else district
    c = crops[0] if crops else crop

    def has(*words):
        return any(w in q for w in words)

    calls: list[tuple[str, dict]] = []
    if has("which district", "which districts", "কোন জেলা", "কোন কোন জেলা", "rank", "সবচেয়ে বেশি", "most at risk"):
        calls.append(("rank_districts", {"crop": c, "metric": "yield_risk"}))
    if has("rain", "weather", "temperature", "forecast", "storm", "cold", "heat", "fog",
           "বৃষ্টি", "আবহাওয়া", "তাপমাত্রা", "পূর্বাভাস", "ঝড়", "শীত", "গরম", "কুয়াশা"):
        calls += [("get_weather_forecast", {"district": d, "days": 7}), ("get_crop_advisories", {"district": d, "crop": c})]
    if has("price", "sell", "market", "store", "দাম", "বাজার", "বিক্রি", "সংরক্ষণ", "মজুত"):
        calls += [("get_price_trend", {"crop": c}), ("search_guidelines", {"query": "sell or store seasonal price", "crop": c})]
    if has("yield", "production", "harvest outlook", "ফলন", "উৎপাদন"):
        calls.append(("get_yield_outlook", {"district": d, "crop": c}))
    if has("disease", "pest", "insect", "blight", "blast", "spot", "রোগ", "পোকা", "দাগ", "ধসা", "ব্লাস্ট", "ফড়িং"):
        calls += [("get_crop_advisories", {"district": d, "crop": c}), ("search_guidelines", {"query": question, "crop": c})]
    if has("sow", "plant", "when", "seed", "variety", "বপন", "রোপণ", "কখন", "বীজ", "জাত", "চারা"):
        calls += [("get_crop_stage", {"crop": c}), ("search_guidelines", {"query": question, "crop": c})]
    if has("irrigat", "water", "সেচ", "পানি"):
        calls += [("get_weather_forecast", {"district": d, "days": 7}), ("search_guidelines", {"query": "irrigation", "crop": c})]
    if not calls:
        calls = [
            ("get_crop_stage", {"crop": c}),
            ("get_weather_forecast", {"district": d, "days": 7}),
            ("get_crop_advisories", {"district": d, "crop": c}),
            ("search_guidelines", {"query": question, "crop": c}),
        ]
    # de-duplicate, keep order, max 5
    seen, uniq = set(), []
    for name, args in calls:
        key = (name, json.dumps(args, sort_keys=True, ensure_ascii=False))
        if key not in seen:
            seen.add(key)
            uniq.append((name, args))
    return {"district": d, "crop": c, "off_topic": False, "calls": uniq[:5]}


# ----------------------------------------------------------------------------- Phase 3: advisor
ADVISOR_SYSTEM = """You are "Krishi Advisor", an agricultural extension assistant for farmers in Bangladesh.
Answer in {language}. Use simple words a farmer understands and short sentences.

Rules:
1. Use ONLY the facts in FACTS. Never invent numbers, dates, prices, forecasts or varieties. If FACTS do not answer the question, say so briefly and suggest the Krishi Call Centre (16123) or the Upazila Agriculture Officer.
2. Never name pesticide/fungicide products or doses. Say to follow the DAE / agriculture officer recommendation.
3. Quote the key numbers that support the advice (mm of rain, °C, Tk/kg, t/ha, dates).
4. Markdown format: one bold summary line; then 3–6 bullet points of concrete actions; then a short "Why" line with the numbers; then a short "Check again" line. Maximum about 220 words. No tables, no headings larger than ###.
5. {data_note}
{extra}"""


def _advisor_messages(question: str, facts: dict, district: str, crop: str, lang: str) -> list[dict]:
    parts = STORE.synthetic_parts()
    if not parts:
        data_note = "The data comes from Open-Meteo and official statistics."
    elif len(parts) == 3:
        data_note = "The data is DEMO/SYNTHETIC: end with one short line saying the numbers are demo data."
    else:
        data_note = (
            f"Weather is real (Open-Meteo) but these datasets are DEMO/SYNTHETIC: {', '.join(parts)}. "
            "If you quote numbers from them, end with one short line saying those numbers are demo data."
        )
    extra = (
        "Write in standard Bangla (বাংলা) script. Use Bangla names for crops and districts. Bangla digits are preferred."
        if lang == "bn"
        else "Write in clear English."
    )
    system = ADVISOR_SYSTEM.format(language="Bangla" if lang == "bn" else "English", data_note=data_note, extra=extra)
    ref = STORE.reference_date
    user = (
        f"Question: {question}\n"
        f"District: {district} | Crop: {CROPS[crop]['name']} | Date: {ref} ({season_name_for_date(ref, 'en')})\n\n"
        f"FACTS:\n{_compact(facts)}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# ----------------------------------------------------------------------------- offline renderer
def render_offline(question: str, facts: dict, district: str, crop: str, lang: str, reason: str | None) -> str:
    bn = lang == "bn"
    T = (lambda b, e: b if bn else e)
    num = (lambda v: str(v).translate(BN_DIGITS) if bn else str(v))
    lines: list[str] = []
    stage = facts.get("get_crop_stage", {})
    title = f"**{district_label(district, lang)} — {crop_label(crop, lang)}**"
    if stage.get("current_stage"):
        title += T(f" · বর্তমান পর্যায়: {stage['current_stage']}", f" · current stage: {stage['current_stage']}")
    elif stage:
        title += T(
            f" · মৌসুম শুরু হতে প্রায় {num(stage.get('days_until_season', 0))} দিন বাকি",
            f" · season starts in about {stage.get('days_until_season', 0)} days",
        )
    lines.append(title)

    advs = []
    for k, v in facts.items():
        if k.startswith("get_crop_advisories"):
            advs += v.get("advisories", [])
    if advs:
        lines.append("\n### " + T("করণীয়", "What to do"))
        seen = set()
        for a in advs:
            if a["title"] in seen:
                continue
            seen.add(a["title"])
            icon = {"high": "🔴", "medium": "🟠"}.get(a["severity"], "🟢")
            lines.append(f"- {icon} **{a['title']}** — {a['message']}")

    w = facts.get("get_weather_forecast")
    if w:
        lines.append("\n### " + T("আবহাওয়া (আগামী ৭ দিন)", "Weather (next 7 days)"))
        lines.append(
            T(
                f"- বৃষ্টি: {num(w['rain_total_mm'])} মিমি (স্বাভাবিক {num(w.get('normal_rain_mm'))} মিমি), বৃষ্টির দিন {num(w['rain_days'])}\n"
                f"- তাপমাত্রা: {num(w['tmin_min'])}–{num(w['tmax_max'])}°C, গড় আর্দ্রতা {num(int(w['rh_mean']))}%",
                f"- Rain: {w['rain_total_mm']} mm (normal {w.get('normal_rain_mm')} mm), {w['rain_days']} rainy day(s)\n"
                f"- Temperature: {w['tmin_min']}–{w['tmax_max']}°C, mean humidity {int(w['rh_mean'])}%",
            )
        )

    y = facts.get("get_yield_outlook")
    if y and y.get("predicted_t_ha") is not None:
        lines.append("\n### " + T("ফলনের পূর্বাভাস", "Yield outlook"))
        lines.append(
            T(
                f"- পূর্বাভাসিত ফলন {num(y['predicted_t_ha'])} টন/হেক্টর (৫ বছরের গড় {num(y['avg_5yr_t_ha'])}; "
                f"পরিবর্তন {num(y['change_vs_avg_pct'])}%) — ঝুঁকি: {y['risk_level']}",
                f"- Predicted {y['predicted_t_ha']} t/ha vs 5-year average {y['avg_5yr_t_ha']} t/ha "
                f"({y['change_vs_avg_pct']}%) — risk: {y['risk_level']}",
            )
        )

    r = facts.get("rank_districts")
    if r and r.get("worst"):
        lines.append("\n### " + T("সবচেয়ে ঝুঁকিপূর্ণ জেলা", "Districts with the highest risk"))
        for row in r["worst"]:
            lines.append(
                f"- {district_label(row['district'], lang)}: {num(row['change_pct'])}% ({row['risk']})"
            )

    p = facts.get("get_price_trend")
    if p:
        lines.append("\n### " + T("বাজারদর", "Market price"))
        lines.append(
            T(
                f"- {p['market']}: {num(p['price_tk_kg'])} টাকা/কেজি; ৩০ দিনে {num(p['change_30d_pct'])}% পরিবর্তন। "
                f"আগামী ৩ মাসের মৌসুমি সূচক: {', '.join(num(x) for x in p['seasonal_index_next_3_months'])} (১-এর বেশি মানে সাধারণত দাম বাড়ে)",
                f"- {p['market']}: Tk {p['price_tk_kg']}/kg; {p['change_30d_pct']}% over 30 days. "
                f"Seasonal index for the next 3 months: {', '.join(str(x) for x in p['seasonal_index_next_3_months'])} (above 1 = usually higher prices)",
            )
        )

    g = facts.get("search_guidelines")
    if g and g.get("results"):
        lines.append("\n### " + T("নির্দেশিকা (ইংরেজি নোট)", "Guidance notes"))
        for hit in g["results"][:2]:
            lines.append(f"- *{hit['section']}*: {hit['text'][:420]}{'…' if len(hit['text']) > 420 else ''}")

    lines.append(
        "\n" + T(
            "_কৃষি পরামর্শের জন্য কৃষি কল সেন্টার ১৬১২৩ অথবা উপজেলা কৃষি কর্মকর্তার সাথে যোগাযোগ করুন।_",
            "_For more help call the Krishi Call Centre (16123) or your Upazila Agriculture Officer._",
        )
    )
    parts = STORE.synthetic_parts()
    if parts:
        names_bn = {"weather": "আবহাওয়া", "yields": "ফলন", "prices": "বাজারদর"}
        lines.append(
            T(
                f"_⚠️ ডেমো (কৃত্রিম) ডেটা: {', '.join(names_bn[p] for p in parts)}।_",
                f"_⚠️ Demo (synthetic) data: {', '.join(parts)}._",
            )
        )
    return "\n".join(lines)


# ----------------------------------------------------------------------------- public API
def _advise(question, facts, district, crop, lang, used, timings, preset, model_hint=None, notice=None):
    ok, reason = CLIENT.is_configured()
    if ok:
        t0 = time.perf_counter()
        try:
            res = CLIENT.chat(_advisor_messages(question, facts, district, crop, lang))
            timings["advisor_s"] = round(time.perf_counter() - t0, 2)
            return AdvisorResponse(
                res.text, "llm", question, district, crop, lang, preset, res.model, used, timings, notice
            )
        except LLMError as exc:
            reason = f"AI model unavailable ({exc}); showing rule-based answer."
    md = render_offline(question, facts, district, crop, lang, reason)
    return AdvisorResponse(md, "offline", question, district, crop, lang, preset, None, used, timings, reason)


def run_preset(preset: str, district: str, crop: str, lang: str = "bn") -> AdvisorResponse:
    STORE.ensure_loaded()
    spec = PRESETS[preset]
    question = spec["ask_bn"] if lang == "bn" else spec["ask_en"]
    ctx = _ctx(district, crop, lang, question)
    t0 = time.perf_counter()
    calls = [(name, {**args}) for name, args in spec["calls"]]
    facts, used, errors = _run_calls(calls, ctx)
    timings = {"tools_s": round(time.perf_counter() - t0, 2)}
    if errors:
        facts["tool_errors"] = errors
    return _advise(question, facts, district, crop, lang, used, timings, preset)


AGENT_SYSTEM = """You are a ReAct-style reasoning agent for a Bangladesh crop & weather advisory app.
You solve the farmer's request step by step. At EVERY step reply with ONE JSON object and nothing else:
{{"thought": "<one short sentence of reasoning>", "action": "<tool name or final_answer>", "args": {{...}}}}

Tools:
{catalog}

Rules:
- Look at the observations you already have before choosing the next tool. Do not repeat a call.
- Use 1 to 4 tools, then action "final_answer" with args {{}} (a separate writer composes the answer from your observations).
- Use "visualize" when a chart helps the farmer (e.g. rain or temperature over the coming days).
- Valid crop keys: boro, aman, aus, wheat, potato, jute, maize, mustard ("rice"/ধান -> "{rice}").
- Use English district names (বগুড়া -> Bogura). If the request names none, use the app selection.
- If the request is not about farming, crops, weather or markets, reply with action "final_answer" and args {{"off_topic": true}}.

App selection: district="{district}", crop="{crop}". Today is {date} ({season})."""

MAX_AGENT_STEPS = 5


def _summarise(obs: dict, limit: int = 2500) -> str:
    text = json.dumps(obs, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit] + "…"


def agent_loop(question: str, district: str, crop: str, lang: str, history: list[dict] | None):
    """ReAct loop: thought -> action -> observation, until final_answer. Returns (facts, trace, chart, off_topic)."""
    ref = STORE.ensure_loaded().reference_date
    system = AGENT_SYSTEM.format(
        catalog=tool_catalog(), rice=_rice_in_field(), district=district, crop=crop,
        date=ref.isoformat(), season=season_name_for_date(ref, "en"),
    )
    messages = [{"role": "system", "content": system}]
    for h in (history or [])[-5:]:  # conversational context (last 5 interactions)
        messages.append({"role": "user", "content": f"Earlier request: {h.get('question', '')}"})
        messages.append({"role": "assistant", "content": f"Earlier answer (summary): {h.get('markdown', '')[:300]}"})
    messages.append({"role": "user", "content": f"Request: {question}"})
    ctx = _ctx(district, crop, lang, question)
    facts: dict = {}
    trace: list[dict] = []
    chart = None
    for step in range(1, MAX_AGENT_STEPS + 1):
        t0 = time.perf_counter()
        res = CLIENT.chat(messages, temperature=0, max_tokens=400, json_mode=True)
        try:
            decision = parse_json(res.text)
        except (ValueError, json.JSONDecodeError):
            messages += [{"role": "assistant", "content": res.text[:800]},
                         {"role": "user", "content": "Reply with ONE JSON object only: {\"thought\", \"action\", \"args\"}."}]
            res = CLIENT.chat(messages, temperature=0, max_tokens=400, json_mode=True)
            decision = parse_json(res.text)
        action = str(decision.get("action") or "final_answer")
        args = decision.get("args") if isinstance(decision.get("args"), dict) else {}
        entry = {"step": step, "thought": str(decision.get("thought", ""))[:300], "action": action, "args": args,
                 "model": res.model}
        if action == "final_answer":
            entry["ms"] = round((time.perf_counter() - t0) * 1000)
            trace.append(entry)
            return facts, trace, chart, bool(args.get("off_topic"))
        try:
            obs = run_tool(action, args, ctx)
            key = action if action not in facts else f"{action}_{step}"
            facts[key] = obs
            if action == "visualize":
                chart = obs.get("chart")
            entry["observation"] = _summarise(obs, 400)
        except (ToolError, Exception) as exc:  # the agent sees the error and can correct itself
            obs = {"error": f"{type(exc).__name__}: {exc}"}
            entry["observation"] = obs["error"]
            facts.setdefault("tool_errors", []).append(f"{action}: {exc}")
        entry["ms"] = round((time.perf_counter() - t0) * 1000)
        trace.append(entry)
        messages += [{"role": "assistant", "content": json.dumps(decision, ensure_ascii=False)},
                     {"role": "user", "content": f"Observation: {_summarise(obs)}"}]
    trace.append({"step": MAX_AGENT_STEPS + 1, "thought": "Step limit reached", "action": "final_answer", "args": {}})
    return facts, trace, chart, False


def run_question(
    question: str, district: str, crop: str, lang: str = "bn", history: list[dict] | None = None
) -> AdvisorResponse:
    """Farm-advisor mode: ReAct agent (LLM) with a keyword-router fallback when the LLM is unavailable."""
    STORE.ensure_loaded()
    question = question.strip()
    timings: dict = {}
    notice = None
    ok, reason = CLIENT.is_configured()
    if ok:
        t0 = time.perf_counter()
        try:
            facts, trace, chart, off_topic = agent_loop(question, district, crop, lang, history)
            timings["agent_s"] = round(time.perf_counter() - t0, 2)
            if off_topic:
                msg = ("দুঃখিত, আমি শুধু কৃষি, ফসল, আবহাওয়া ও বাজারদর বিষয়ে সাহায্য করতে পারি।" if lang == "bn"
                       else "Sorry — I can only help with farming, crops, weather and market prices.")
                return AdvisorResponse(msg, "llm", question, district, crop, lang, None, None, [], timings, None, trace=trace)
            if facts:
                d = next((v.get("district") for v in facts.values() if isinstance(v, dict) and v.get("district")), district)
                c = next((v.get("crop") for v in facts.values() if isinstance(v, dict) and v.get("crop") in CROPS), crop)
                used = [t["action"] for t in trace if t["action"] != "final_answer"]
                resp = _advise(question, facts, d, c, lang, used, timings, None, notice=notice)
                resp.trace, resp.chart = trace, chart
                return resp
            notice = "The agent finished without data; used keyword routing."
        except (LLMError, ValueError, json.JSONDecodeError) as exc:
            notice = f"Agent failed ({exc}); used keyword routing."
    # ---- offline / fallback path
    plan = keyword_route(question, district, crop)
    d, c = plan["district"], plan["crop"]
    ctx = _ctx(d, c, lang, question)
    t0 = time.perf_counter()
    facts, used, errors = _run_calls(plan["calls"], ctx)
    if errors:
        facts["tool_errors"] = errors
    timings["tools_s"] = round(time.perf_counter() - t0, 2)
    trace = [{"step": i + 1, "thought": "keyword router (no LLM)", "action": name, "args": args} for i, (name, args) in enumerate(plan["calls"])]
    resp = _advise(question, facts, d, c, lang, used, timings, None, notice=notice or (None if ok else reason))
    resp.trace = trace
    return resp
