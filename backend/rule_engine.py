"""Deterministic advisory rules: crop stage + weather forecast -> advisories (English & Bangla).

The LLM never invents these facts; it only rewrites them in friendly language.
Thresholds are general agronomic guidance — always confirm with the local Upazila
Agriculture Officer (DAE) before acting, especially for pesticide use.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import timedelta

import pandas as pd

from .crop_calendar import current_or_next_season, get_stage
from .data_store import STORE
from .districts import BN_DIGITS, crop_label, district_label
from .features import HEAT_THRESHOLD

SEVERITY_RANK = {"high": 0, "medium": 1, "info": 2}
HAOR_DISTRICTS = {"Sunamganj", "Sylhet", "Habiganj", "Moulvibazar", "Kishoreganj", "Netrokona"}
HEAVY_RAIN_MM = 44.0  # BMD: 44–88 mm/24 h is "heavy" rainfall


@dataclass
class Advisory:
    id: str
    severity: str  # high | medium | info
    category: str
    title_en: str
    title_bn: str
    message_en: str
    message_bn: str
    evidence: dict = field(default_factory=dict)

    def title(self, lang: str) -> str:
        return self.title_bn.translate(BN_DIGITS) if lang == "bn" else self.title_en

    def message(self, lang: str) -> str:
        return self.message_bn.translate(BN_DIGITS) if lang == "bn" else self.message_en

    def to_dict(self, lang: str | None = None) -> dict:
        d = asdict(self)
        if lang:
            d["title"] = self.title(lang)
            d["message"] = self.message(lang)
        return d


# ----------------------------------------------------------------------------- weather summary
def summarize_forecast(district: str, days: int = 7) -> dict:
    """Key numbers for the next `days` days plus the last 7 observed days."""
    fc = STORE.get_forecast(district, days=16)
    recent = STORE.get_recent_weather(district, days=7)
    if fc.empty:
        return {}
    nxt = fc.head(days)
    n3 = fc.head(3)
    ref = STORE.reference_date
    clim = STORE.climatology(district, ref + timedelta(days=1), ref + timedelta(days=days))
    last_sm = float(recent["soil_moisture"].iloc[-1]) if not recent.empty else None
    return {
        "district": district,
        "reference_date": str(ref),
        "days": int(len(nxt)),
        "rain_total_mm": round(float(nxt["rain_mm"].sum()), 1),
        "rain_next3_mm": round(float(n3["rain_mm"].sum()), 1),
        "rain_max_day_mm": round(float(nxt["rain_mm"].max()), 1),
        "rain_max_day_date": str(nxt.loc[nxt["rain_mm"].idxmax(), "date"]),
        "rain_max_next3_mm": round(float(n3["rain_mm"].max()), 1),
        "rain_days": int((nxt["rain_mm"] >= 1).sum()),
        "heavy_rain_days": int((nxt["rain_mm"] >= HEAVY_RAIN_MM).sum()),
        "tmax_max": round(float(nxt["tmax"].max()), 1),
        "tmax_mean": round(float(nxt["tmax"].mean()), 1),
        "tmin_min": round(float(nxt["tmin"].min()), 1),
        "tmin_mean": round(float(nxt["tmin"].mean()), 1),
        "rh_mean": round(float(nxt["rh_mean"].mean()), 0),
        "et0_total_mm": round(float(nxt["et0_mm"].sum()), 1),
        "soil_moisture_now": round(last_sm, 3) if last_sm is not None else None,
        "rain_last7_mm": round(float(recent["rain_mm"].sum()), 1) if not recent.empty else None,
        "rain_16d_mm": round(float(fc["rain_mm"].sum()), 1),
        "normal_rain_mm": clim.get("rain_total_normal"),
        "normal_tmax": clim.get("tmax_mean_normal"),
        "normal_tmin": clim.get("tmin_mean_normal"),
        "daily": [
            {
                "date": str(r.date),
                "tmax": float(r.tmax),
                "tmin": float(r.tmin),
                "rain_mm": float(r.rain_mm),
                "rh": float(r.rh_mean),
            }
            for r in nxt.itertuples()
        ],
    }


# ----------------------------------------------------------------------------- rules
def _count(df: pd.DataFrame, mask) -> int:
    return int(mask.sum()) if len(df) else 0


def evaluate(district: str, crop: str) -> list[Advisory]:
    """Run all rules for one district and crop. Returns advisories sorted by severity."""
    STORE.ensure_loaded()
    ref = STORE.reference_date
    fc = STORE.get_forecast(district, days=16)
    if fc.empty:
        return []
    w7, w3 = fc.head(7), fc.head(3)
    s = summarize_forecast(district, 7)
    stage = get_stage(crop, ref)
    dl_en, dl_bn = district_label(district, "en"), district_label(district, "bn")
    cl_en, cl_bn = crop_label(crop, "en"), crop_label(crop, "bn")
    out: list[Advisory] = []

    # --- off-season --------------------------------------------------------
    if stage is None:
        hy, start, _end, status = current_or_next_season(crop, ref)
        days = (start - ref).days
        out.append(
            Advisory(
                "off_season", "info", "calendar",
                f"{cl_en} is not in the field now",
                f"{cl_bn} এখন মাঠে নেই",
                f"The next {cl_en} season starts around {start:%d %b %Y} (in about {days} days). "
                "Plan seed, land preparation and inputs in advance.",
                f"পরবর্তী {cl_bn} মৌসুম শুরু হবে প্রায় {start:%d-%m-%Y} তারিখে (প্রায় {days} দিন পর)। "
                "আগেভাগে বীজ, জমি তৈরি ও উপকরণের পরিকল্পনা করুন।",
                {"next_season_start": str(start), "days_until": days},
            )
        )
        return out

    stype = stage.stype
    st_en, st_bn = stage.label("en"), stage.label("bn")
    ev_stage = {"stage": stage.key, "stage_type": stype}

    # --- 1. heavy rain in next 3 days ---------------------------------------
    if s["rain_max_next3_mm"] >= HEAVY_RAIN_MM:
        day = w3.loc[w3["rain_mm"].idxmax(), "date"]
        extra_en = extra_bn = ""
        if stype == "harvest":
            extra_en = " Harvest mature crop before the rain if possible and keep harvested crop covered and dry."
            extra_bn = " সম্ভব হলে বৃষ্টির আগেই পাকা ফসল কেটে ফেলুন এবং কাটা ফসল ঢেকে শুকনো রাখুন।"
        elif stype == "sowing":
            extra_en = " Delay sowing/transplanting until excess water drains."
            extra_bn = " অতিরিক্ত পানি নেমে না যাওয়া পর্যন্ত বপন/রোপণ পিছিয়ে দিন।"
        out.append(
            Advisory(
                "heavy_rain", "high", "rain",
                "Heavy rain expected",
                "ভারী বৃষ্টির সম্ভাবনা",
                f"Up to {s['rain_max_next3_mm']} mm of rain is forecast on {day:%d %b} in {dl_en}. "
                "Postpone fertilizer and pesticide application and clear field drains." + extra_en,
                f"{dl_bn} জেলায় {day:%d-%m} তারিখে {s['rain_max_next3_mm']} মিমি পর্যন্ত বৃষ্টির পূর্বাভাস আছে। "
                "সার ও কীটনাশক প্রয়োগ স্থগিত রাখুন এবং জমির নালা পরিষ্কার রাখুন।" + extra_bn,
                {**ev_stage, "max_rain_mm": s["rain_max_next3_mm"], "date": str(day)},
            )
        )
    # --- 2. light/moderate rain -> no spraying -------------------------------
    elif float(fc.head(2)["rain_mm"].sum()) >= 10 and stype != "harvest":
        rain2 = round(float(fc.head(2)["rain_mm"].sum()), 1)
        out.append(
            Advisory(
                "rain_no_spray", "medium", "spray",
                "Rain soon — avoid spraying",
                "শীঘ্রই বৃষ্টি — স্প্রে করবেন না",
                f"About {rain2} mm of rain is expected in the next 2 days. Rain can wash off spray and "
                "top-dressed fertilizer; wait for a dry spell.",
                f"আগামী ২ দিনে প্রায় {rain2} মিমি বৃষ্টি হতে পারে। বৃষ্টিতে স্প্রে ও উপরি সার ধুয়ে যেতে পারে; "
                "শুকনো আবহাওয়ার জন্য অপেক্ষা করুন।",
                {**ev_stage, "rain_next2_mm": rain2},
            )
        )

    # --- 3. flood / flash-flood risk ----------------------------------------
    if s["rain_total_mm"] >= 150:
        haor = crop == "boro" and district in HAOR_DISTRICTS and stype in ("filling", "harvest", "flowering")
        out.append(
            Advisory(
                "flood_risk", "high", "flood",
                "Flash-flood risk" if haor else "Waterlogging / flood risk",
                "আগাম বন্যার ঝুঁকি" if haor else "জলাবদ্ধতা / বন্যার ঝুঁকি",
                (
                    f"{s['rain_total_mm']} mm of rain is forecast over 7 days. "
                    + (
                        "In haor areas, harvest Boro as soon as about 80% of grains are ripe. "
                        if haor
                        else "Keep drains open, protect seedbeds and stored seed, and move livestock feed to higher ground. "
                    )
                    + "Follow Bangladesh Meteorological Department (BMD) and FFWC flood bulletins."
                ),
                (
                    f"৭ দিনে মোট {s['rain_total_mm']} মিমি বৃষ্টির পূর্বাভাস আছে। "
                    + (
                        "হাওর এলাকায় ধানের প্রায় ৮০% দানা পাকলেই বোরো ধান কেটে ফেলুন। "
                        if haor
                        else "নালা খোলা রাখুন, বীজতলা ও সংরক্ষিত বীজ রক্ষা করুন, গবাদিপশুর খাদ্য উঁচু স্থানে রাখুন। "
                    )
                    + "আবহাওয়া অধিদপ্তর (BMD) ও বন্যা পূর্বাভাস কেন্দ্রের (FFWC) বুলেটিন অনুসরণ করুন।"
                ),
                {**ev_stage, "rain_7d_mm": s["rain_total_mm"], "haor": haor},
            )
        )

    # --- 4. heat stress at sensitive stages ----------------------------------
    heat_t = HEAT_THRESHOLD.get(crop, 35)
    heat_days = _count(w7, w7["tmax"] >= heat_t)
    if heat_days and stype in ("flowering", "filling"):
        if crop in ("boro", "aman", "aus"):
            act_en = "Keep 5–7 cm of standing water in the field to cool the crop during flowering."
            act_bn = "ফুল আসার সময় ফসল ঠান্ডা রাখতে জমিতে ৫–৭ সেমি পানি ধরে রাখুন।"
        elif crop == "wheat":
            act_en = "Give a light irrigation; avoid water stress during heading and grain filling."
            act_bn = "হালকা সেচ দিন; শিষ ও দানা পুষ্ট হওয়ার সময় পানির ঘাটতি হতে দেবেন না।"
        else:
            act_en = "Irrigate in the evening or early morning and avoid water stress."
            act_bn = "সন্ধ্যায় বা ভোরে সেচ দিন এবং পানির ঘাটতি এড়িয়ে চলুন।"
        out.append(
            Advisory(
                "heat_stress", "high", "heat",
                f"Heat stress at {st_en.lower()}",
                f"{st_bn} পর্যায়ে তাপ-চাপ",
                f"Maximum temperature may reach {s['tmax_max']}°C ({heat_days} day(s) ≥ {heat_t}°C) while {cl_en} is at "
                f"the {st_en.lower()} stage. High heat at this stage can reduce grain set. {act_en}",
                f"{cl_bn} এখন {st_bn} পর্যায়ে আছে, আর সর্বোচ্চ তাপমাত্রা {s['tmax_max']}°C পর্যন্ত উঠতে পারে "
                f"({heat_days} দিন ≥ {heat_t}°C)। এ সময় অতিরিক্ত গরমে দানা কম হতে পারে। {act_bn}",
                {**ev_stage, "tmax_max": s["tmax_max"], "heat_days": heat_days, "threshold": heat_t},
            )
        )

    # --- 5. cold stress for Boro seedlings / young crop ----------------------
    cold_days = _count(w7, w7["tmin"] <= 10)
    if cold_days and crop == "boro" and stage.key in ("seedbed", "transplanting"):
        out.append(
            Advisory(
                "cold_boro", "high", "cold",
                "Cold wave risk for Boro seedlings",
                "বোরো চারায় শৈত্যপ্রবাহের ঝুঁকি",
                f"Night temperature may fall to {s['tmin_min']}°C ({cold_days} night(s) ≤ 10°C). Cover seedbeds with "
                "transparent polythene at night and remove it during the day, keep a thin layer of water in the seedbed, "
                "and delay transplanting during the cold spell.",
                f"রাতের তাপমাত্রা {s['tmin_min']}°C পর্যন্ত নামতে পারে ({cold_days} রাত ≤ ১০°C)। রাতে বীজতলা স্বচ্ছ "
                "পলিথিন দিয়ে ঢেকে দিন ও দিনে খুলে দিন, বীজতলায় অল্প পানি রাখুন এবং শৈত্যপ্রবাহের সময় চারা রোপণ পিছিয়ে দিন।",
                {**ev_stage, "tmin_min": s["tmin_min"], "cold_nights": cold_days},
            )
        )

    # --- 6. potato late blight weather --------------------------------------
    if crop == "potato" and stype in ("vegetative", "filling"):
        blight_days = _count(w7, (w7["tmin"].between(10, 20)) & (w7["rh_mean"] >= 85))
        if blight_days >= 3:
            out.append(
                Advisory(
                    "late_blight", "high", "disease",
                    "Late blight–favourable weather",
                    "আলুর নাবি ধসা রোগের অনুকূল আবহাওয়া",
                    f"{blight_days} of the next 7 days are cool and humid (night 10–20°C, humidity ≥85%), which favours "
                    "late blight. Inspect leaves for dark water-soaked spots, avoid irrigating over the leaves, and apply a "
                    "preventive fungicide only as recommended by your Upazila Agriculture Officer.",
                    f"আগামী ৭ দিনের {blight_days} দিন ঠান্ডা ও আর্দ্র (রাতে ১০–২০°C, আর্দ্রতা ≥৮৫%) থাকতে পারে, যা নাবি ধসা "
                    "রোগের জন্য অনুকূল। পাতায় কালচে ভেজা দাগ আছে কি না দেখুন, পাতার উপর দিয়ে সেচ দেবেন না, এবং উপজেলা "
                    "কৃষি কর্মকর্তার পরামর্শ অনুযায়ী প্রতিরোধমূলক ছত্রাকনাশক দিন।",
                    {**ev_stage, "favourable_days": blight_days},
                )
            )

    # --- 7. wheat blast weather at heading -----------------------------------
    if crop == "wheat" and stype in ("flowering", "filling"):
        blast_days = _count(w7, (w7["tmax"].between(25, 32)) & (w7["rh_mean"] >= 80) & (w7["rain_mm"] >= 1))
        if blast_days >= 2:
            out.append(
                Advisory(
                    "wheat_blast", "high", "disease",
                    "Wheat blast risk",
                    "গমের ব্লাস্ট রোগের ঝুঁকি",
                    f"Warm, humid and wet weather on {blast_days} day(s) during heading favours wheat blast. Check spikes for "
                    "bleached (white) heads and contact your agriculture officer about a preventive fungicide.",
                    f"শিষ বের হওয়ার সময় {blast_days} দিন উষ্ণ, আর্দ্র ও বৃষ্টিময় আবহাওয়া গমের ব্লাস্ট রোগের অনুকূল। "
                    "শিষ সাদা হয়ে যাচ্ছে কি না দেখুন এবং প্রতিরোধমূলক ছত্রাকনাশকের জন্য কৃষি কর্মকর্তার সাথে যোগাযোগ করুন।",
                    {**ev_stage, "favourable_days": blast_days},
                )
            )

    # --- 8. brown planthopper watch for Aman ---------------------------------
    if crop == "aman" and stype in ("vegetative", "flowering") and s["rh_mean"] >= 85 and s["tmin_mean"] >= 24:
        out.append(
            Advisory(
                "bph_watch", "medium", "pest",
                "Watch for brown planthopper",
                "বাদামি গাছফড়িং-এর দিকে নজর রাখুন",
                "Warm, humid weather favours brown planthopper (BPH). Check the base of rice plants every few days; "
                "if hoppers build up, open the canopy by draining the field for a few days and consult your agriculture officer.",
                "উষ্ণ ও আর্দ্র আবহাওয়ায় বাদামি গাছফড়িং বাড়তে পারে। কয়েক দিন পরপর ধানগাছের গোড়া পরীক্ষা করুন; "
                "ফড়িং বাড়লে কয়েক দিন জমির পানি সরিয়ে দিন এবং কৃষি কর্মকর্তার পরামর্শ নিন।",
                {**ev_stage, "rh_mean": s["rh_mean"], "tmin_mean": s["tmin_mean"]},
            )
        )

    # --- 9. dry spell / irrigation need --------------------------------------
    sm = s.get("soil_moisture_now")
    dry = s["rain_total_mm"] < 5 and (s["et0_total_mm"] >= 22 or (sm is not None and sm < 0.22))
    if dry and stype not in ("harvest",):
        tips_en = {
            "boro": "Use alternate wetting and drying (AWD): irrigate when the water level falls about 15 cm below the soil surface in an observation pipe, but keep standing water from flowering until grain filling.",
            "wheat": "Irrigate at critical stages: crown root initiation (about 3 weeks after sowing), booting/heading and grain filling.",
            "potato": "Irrigate furrows lightly so that water does not cover the ridges; stop irrigation about 7–10 days before harvest.",
            "maize": "Irrigate especially at tasseling and silking, the most water-sensitive stages.",
            "mustard": "Give a light irrigation, ideally before flowering.",
        }
        tips_bn = {
            "boro": "পর্যায়ক্রমে ভেজানো ও শুকানো (AWD) পদ্ধতি ব্যবহার করুন: পর্যবেক্ষণ পাইপে পানি মাটির প্রায় ১৫ সেমি নিচে নামলে সেচ দিন, তবে ফুল আসা থেকে দানা পুষ্ট হওয়া পর্যন্ত জমিতে পানি রাখুন।",
            "wheat": "গুরুত্বপূর্ণ সময়ে সেচ দিন: মুকুট শিকড় গজানোর সময় (বপনের প্রায় ৩ সপ্তাহ পর), শিষ বের হওয়ার সময় ও দানা পুষ্ট হওয়ার সময়।",
            "potato": "নালায় হালকা সেচ দিন যাতে পানি আইলের উপরে না ওঠে; আলু তোলার ৭–১০ দিন আগে সেচ বন্ধ করুন।",
            "maize": "বিশেষ করে মোচা ও ফুল আসার সময় সেচ দিন — এ সময় পানির প্রয়োজন সবচেয়ে বেশি।",
            "mustard": "হালকা সেচ দিন, সম্ভব হলে ফুল আসার আগে।",
        }
        if stype == "sowing":
            tip_en = "Keep the seedbed/topsoil moist for good germination and establishment; give a light irrigation if the surface dries."
            tip_bn = "ভালো অঙ্কুরোদগম ও চারা গজানোর জন্য বীজতলা/উপরের মাটি ভেজা রাখুন; মাটি শুকিয়ে গেলে হালকা সেচ দিন।"
        else:
            tip_en = tips_en.get(crop, "Irrigate to avoid water stress.")
            tip_bn = tips_bn.get(crop, "পানির ঘাটতি এড়াতে সেচ দিন।")
        out.append(
            Advisory(
                "irrigation", "medium", "irrigation",
                "Dry spell — irrigation needed",
                "শুষ্ক আবহাওয়া — সেচ প্রয়োজন",
                f"Only {s['rain_total_mm']} mm of rain is expected in 7 days while crops lose about {s['et0_total_mm']} mm "
                f"of water (ET0). {tip_en}",
                f"আগামী ৭ দিনে মাত্র {s['rain_total_mm']} মিমি বৃষ্টি হতে পারে, অথচ ফসল থেকে প্রায় {s['et0_total_mm']} মিমি "
                f"পানি বাষ্প হয়ে যাবে। {tip_bn}",
                {**ev_stage, "rain_7d_mm": s["rain_total_mm"], "et0_7d_mm": s["et0_total_mm"], "soil_moisture": sm},
            )
        )

    # --- 10. harvest window --------------------------------------------------
    if stype == "harvest" and s["rain_next3_mm"] < 5:
        out.append(
            Advisory(
                "harvest_window", "info", "harvest",
                "Good harvest window",
                "ফসল কাটার উপযুক্ত সময়",
                f"Little rain ({s['rain_next3_mm']} mm) is expected in the next 3 days — a good window to harvest, dry and "
                "store mature crop. Dry grain well before storage to avoid mould.",
                f"আগামী ৩ দিনে খুব কম বৃষ্টি ({s['rain_next3_mm']} মিমি) হতে পারে — পাকা ফসল কাটা, শুকানো ও সংরক্ষণের "
                "ভালো সময়। ছত্রাক এড়াতে সংরক্ষণের আগে দানা ভালোভাবে শুকিয়ে নিন।",
                {**ev_stage, "rain_next3_mm": s["rain_next3_mm"]},
            )
        )

    # --- 11. sowing window -----------------------------------------------------
    if stype == "sowing":
        wait = s["rain_next3_mm"] >= 20
        late_wheat = crop == "wheat" and (ref.month, ref.day) > (12, 7)
        msg_en = f"{cl_en} is in the {st_en.lower()} window."
        msg_bn = f"এখন {cl_bn}: {st_bn} চলছে।"
        if wait:
            msg_en += f" About {s['rain_next3_mm']} mm of rain is expected in 3 days, so wait for the soil to reach workable moisture."
            msg_bn += f" আগামী ৩ দিনে প্রায় {s['rain_next3_mm']} মিমি বৃষ্টি হতে পারে, তাই মাটি জো অবস্থায় আসা পর্যন্ত অপেক্ষা করুন।"
        else:
            msg_en += " Weather looks suitable; use good-quality certified seed and prepare the land well."
            msg_bn += " আবহাওয়া উপযোগী; মানসম্মত প্রত্যয়িত বীজ ব্যবহার করুন এবং জমি ভালোভাবে তৈরি করুন।"
        if late_wheat:
            msg_en += " Wheat sown after early December is more exposed to heat at grain filling — prefer a heat-tolerant variety."
            msg_bn += " ডিসেম্বরের প্রথম সপ্তাহের পর বোনা গম দানা পুষ্ট হওয়ার সময় বেশি গরমে পড়ে — তাপসহিষ্ণু জাত বেছে নিন।"
        out.append(
            Advisory(
                "sowing_window", "medium" if (wait or late_wheat) else "info", "sowing",
                f"{st_en} window", f"{st_bn} চলছে", msg_en, msg_bn,
                {**ev_stage, "rain_next3_mm": s["rain_next3_mm"], "late_wheat": late_wheat},
            )
        )

    if not out:
        out.append(
            Advisory(
                "no_risk", "info", "general",
                "No major weather risk this week",
                "এই সপ্তাহে বড় কোনো আবহাওয়াজনিত ঝুঁকি নেই",
                f"{cl_en} is at the {st_en.lower()} stage. The 7-day forecast ({s['rain_total_mm']} mm rain, "
                f"{s['tmin_min']}–{s['tmax_max']}°C) shows no major risk. Continue normal crop care and field monitoring.",
                f"{cl_bn} এখন {st_bn} পর্যায়ে। ৭ দিনের পূর্বাভাসে ({s['rain_total_mm']} মিমি বৃষ্টি, "
                f"{s['tmin_min']}–{s['tmax_max']}°C) বড় কোনো ঝুঁকি নেই। স্বাভাবিক পরিচর্যা ও মাঠ পর্যবেক্ষণ চালিয়ে যান।",
                ev_stage,
            )
        )
    return sorted(out, key=lambda a: SEVERITY_RANK[a.severity])


def evaluate_all_districts(crop: str) -> pd.DataFrame:
    """Highest-severity advisory per district (for the map / overview)."""
    rows = []
    from .districts import DISTRICT_NAMES

    for d in DISTRICT_NAMES:
        advs = evaluate(d, crop)
        top = advs[0] if advs else None
        rows.append(
            {
                "district": d,
                "severity": top.severity if top else "info",
                "alert": top.title_en if top else "",
                "n_alerts": sum(a.severity != "info" for a in advs),
            }
        )
    return pd.DataFrame(rows)
