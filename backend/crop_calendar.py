"""Simplified crop calendar for Bangladesh (typical windows; local timing varies by variety and area).

Each crop has ordered growth stages with (month, day) windows. Seasons may cross the new year
(e.g. Boro: seedbed in November, harvest in May). The *harvest year* names the season.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

# Stage types drive the rule engine: sowing / vegetative / flowering / filling / harvest
STAGE_TYPES = ("sowing", "vegetative", "flowering", "filling", "harvest")


@dataclass(frozen=True)
class Stage:
    key: str
    label_en: str
    label_bn: str
    stype: str
    start: tuple[int, int]  # (month, day)
    end: tuple[int, int]

    def label(self, lang: str) -> str:
        return self.label_bn if lang == "bn" else self.label_en


CALENDAR: dict[str, list[Stage]] = {
    "boro": [
        Stage("seedbed", "Seedbed", "বীজতলা", "sowing", (11, 15), (12, 31)),
        Stage("transplanting", "Transplanting", "চারা রোপণ", "sowing", (1, 1), (2, 10)),
        Stage("tillering", "Tillering", "কুশি গজানো", "vegetative", (2, 11), (3, 10)),
        Stage("flowering", "Flowering", "ফুল আসা", "flowering", (3, 11), (4, 15)),
        Stage("harvest", "Ripening & harvest", "পাকা ও কাটা", "harvest", (4, 16), (5, 31)),
    ],
    "aman": [
        Stage("seedbed", "Seedbed", "বীজতলা", "sowing", (6, 15), (7, 20)),
        Stage("transplanting", "Transplanting", "চারা রোপণ", "sowing", (7, 21), (8, 31)),
        Stage("tillering", "Tillering", "কুশি গজানো", "vegetative", (9, 1), (9, 25)),
        Stage("flowering", "Flowering", "ফুল আসা", "flowering", (9, 26), (10, 25)),
        Stage("harvest", "Ripening & harvest", "পাকা ও কাটা", "harvest", (10, 26), (12, 15)),
    ],
    "aus": [
        Stage("sowing", "Sowing", "বপন", "sowing", (3, 15), (4, 30)),
        Stage("vegetative", "Vegetative growth", "বাড়ন্ত অবস্থা", "vegetative", (5, 1), (6, 10)),
        Stage("flowering", "Flowering", "ফুল আসা", "flowering", (6, 11), (7, 5)),
        Stage("harvest", "Ripening & harvest", "পাকা ও কাটা", "harvest", (7, 6), (8, 15)),
    ],
    "wheat": [
        Stage("sowing", "Sowing", "বপন", "sowing", (11, 10), (12, 10)),
        Stage("vegetative", "Vegetative growth", "বাড়ন্ত অবস্থা", "vegetative", (12, 11), (1, 25)),
        Stage("heading", "Heading", "শিষ বের হওয়া", "flowering", (1, 26), (2, 25)),
        Stage("grain_filling", "Grain filling", "দানা পুষ্ট হওয়া", "filling", (2, 26), (3, 15)),
        Stage("harvest", "Harvest", "কাটা", "harvest", (3, 16), (4, 5)),
    ],
    "potato": [
        Stage("planting", "Planting", "রোপণ", "sowing", (11, 1), (12, 10)),
        Stage("growth", "Vegetative growth", "বাড়ন্ত অবস্থা", "vegetative", (12, 11), (1, 20)),
        Stage("bulking", "Tuber bulking", "কন্দ গঠন", "filling", (1, 21), (2, 20)),
        Stage("harvest", "Harvest", "আলু তোলা", "harvest", (2, 21), (3, 20)),
    ],
    "jute": [
        Stage("sowing", "Sowing", "বপন", "sowing", (3, 15), (5, 15)),
        Stage("growth", "Vegetative growth", "বাড়ন্ত অবস্থা", "vegetative", (5, 16), (7, 10)),
        Stage("harvest", "Harvest & retting", "পাট কাটা ও জাগ দেওয়া", "harvest", (7, 11), (9, 15)),
    ],
    "maize": [
        Stage("sowing", "Sowing", "বপন", "sowing", (11, 10), (12, 20)),
        Stage("vegetative", "Vegetative growth", "বাড়ন্ত অবস্থা", "vegetative", (12, 21), (2, 15)),
        Stage("tasseling", "Tasseling & silking", "মোচা ও ফুল আসা", "flowering", (2, 16), (3, 20)),
        Stage("grain_filling", "Grain filling", "দানা পুষ্ট হওয়া", "filling", (3, 21), (4, 20)),
        Stage("harvest", "Harvest", "কাটা", "harvest", (4, 21), (5, 20)),
    ],
    "mustard": [
        Stage("sowing", "Sowing", "বপন", "sowing", (10, 15), (11, 20)),
        Stage("vegetative", "Vegetative growth", "বাড়ন্ত অবস্থা", "vegetative", (11, 21), (12, 15)),
        Stage("flowering", "Flowering", "ফুল আসা", "flowering", (12, 16), (1, 15)),
        Stage("pod_filling", "Pod filling", "শুঁটি পুষ্ট হওয়া", "filling", (1, 16), (2, 5)),
        Stage("harvest", "Harvest", "কাটা", "harvest", (2, 6), (2, 28)),
    ],
}


def _md(d: date) -> tuple[int, int]:
    return (d.month, d.day)


def _in_window(md: tuple[int, int], start: tuple[int, int], end: tuple[int, int]) -> bool:
    if start <= end:
        return start <= md <= end
    return md >= start or md <= end  # window crosses new year


def get_stage(crop: str, on: date) -> Stage | None:
    """Growth stage of `crop` on a date, or None if the crop is normally not in the field."""
    md = _md(on)
    for stage in CALENDAR.get(crop, []):
        if _in_window(md, stage.start, stage.end):
            return stage
    return None


def season_bounds(crop: str, harvest_year: int) -> tuple[date, date]:
    """First and last day of the season whose harvest falls in `harvest_year`."""
    stages = CALENDAR[crop]
    s_m, s_d = stages[0].start
    e_m, e_d = stages[-1].end
    start_year = harvest_year - 1 if (s_m, s_d) > (e_m, e_d) else harvest_year
    return date(start_year, s_m, s_d), date(harvest_year, e_m, e_d)


def current_or_next_season(crop: str, on: date) -> tuple[int, date, date, str]:
    """Season relevant on `on`: (harvest_year, start, end, status) with status in in_season / upcoming / finished."""
    for hy in (on.year, on.year + 1):
        start, end = season_bounds(crop, hy)
        if start <= on <= end:
            return hy, start, end, "in_season"
    # not in season: report the next one
    for hy in (on.year, on.year + 1, on.year + 2):
        start, end = season_bounds(crop, hy)
        if start > on:
            return hy, start, end, "upcoming"
    start, end = season_bounds(crop, on.year)
    return on.year, start, end, "finished"


def crops_in_field(on: date) -> list[str]:
    return [c for c in CALENDAR if get_stage(c, on) is not None]


def days_until_sowing(crop: str, on: date) -> int:
    hy, start, _end, status = current_or_next_season(crop, on)
    return 0 if status == "in_season" else (start - on).days


def stage_timeline(crop: str, harvest_year: int) -> list[dict]:
    """Stages with concrete dates for one season (used for the calendar strip in the UI)."""
    season_start, _ = season_bounds(crop, harvest_year)
    out = []
    for st in CALENDAR[crop]:
        y = season_start.year
        start = date(y, *st.start)
        if start < season_start:
            start = date(y + 1, *st.start)
        end = date(start.year, *st.end)
        if end < start:
            end = date(start.year + 1, *st.end)
        out.append({"stage": st, "start": start, "end": end})
    return out


def season_name_for_date(on: date, lang: str = "en") -> str:
    """Bangladesh's three cropping seasons: Rabi (Nov–Feb), Kharif-1 (Mar–Jun), Kharif-2 (Jul–Oct)."""
    m = on.month
    if m in (11, 12, 1, 2):
        return "রবি মৌসুম" if lang == "bn" else "Rabi season"
    if m in (3, 4, 5, 6):
        return "খরিফ-১ মৌসুম" if lang == "bn" else "Kharif-1 season"
    return "খরিফ-২ মৌসুম" if lang == "bn" else "Kharif-2 season"


def window_text(crop: str, lang: str = "en") -> str:
    """Human-readable calendar summary used by tools and the advisor."""
    months_en = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    months_bn = ["জানু", "ফেব্রু", "মার্চ", "এপ্রিল", "মে", "জুন", "জুলাই", "আগস্ট", "সেপ্টে", "অক্টো", "নভে", "ডিসে"]
    months = months_bn if lang == "bn" else months_en
    parts = []
    for st in CALENDAR[crop]:
        parts.append(
            f"{st.label(lang)}: {st.start[1]} {months[st.start[0]-1]} – {st.end[1]} {months[st.end[0]-1]}"
        )
    return "; ".join(parts)


def iter_dates(start: date, end: date):
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)
