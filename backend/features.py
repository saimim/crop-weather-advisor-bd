"""Season-level weather features per district, shared by the sample-data generator and the yield model."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from .crop_calendar import CALENDAR, season_bounds

# Crop-specific stress thresholds (°C). Approximate agronomic thresholds; tune with local experts.
HEAT_THRESHOLD = {
    "boro": 35, "aman": 35, "aus": 35, "wheat": 30, "potato": 30, "jute": 38, "maize": 35, "mustard": 30,
}
COLD_THRESHOLD = {
    "boro": 10, "aman": 12, "aus": 12, "wheat": 5, "potato": 5, "jute": 12, "maize": 8, "mustard": 5,
}

FEATURE_COLUMNS = [
    "rain_total",
    "rain_days",
    "heavy_rain_days",
    "tmax_mean",
    "tmin_mean",
    "heat_days",
    "cold_days",
    "flower_heat_days",
    "humid_cool_days",
    "et0_total",
    "water_balance",
    "sm_mean",
    "max_dry_spell",
]


def _max_dry_spell(rain: np.ndarray, threshold: float = 1.0) -> int:
    best = run = 0
    for r in rain:
        run = run + 1 if r < threshold else 0
        best = max(best, run)
    return best


def _flowering_window(crop: str, harvest_year: int) -> tuple[date, date] | None:
    season_start, _ = season_bounds(crop, harvest_year)
    for st in CALENDAR[crop]:
        if st.stype == "flowering":
            y = season_start.year
            start = date(y, *st.start)
            if start < season_start:
                start = date(y + 1, *st.start)
            end = date(start.year, *st.end)
            if end < start:
                end = date(start.year + 1, *st.end)
            return start, end
    return None


def season_features(weather: pd.DataFrame, crop: str, harvest_year: int, upto: date | None = None) -> pd.DataFrame:
    """Aggregate daily weather into one row per district for a crop season.

    `weather` needs columns: district, date, tmax, tmin, rain_mm, rh_mean, et0_mm, soil_moisture.
    `upto` limits the window (season-to-date) — later days are simply ignored.
    """
    start, end = season_bounds(crop, harvest_year)
    if upto is not None:
        end = min(end, upto)
    dates = pd.to_datetime(weather["date"])
    w = weather.loc[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))].copy()
    if w.empty:
        return pd.DataFrame(columns=["district", *FEATURE_COLUMNS])
    w["date"] = pd.to_datetime(w["date"])

    heat_t = HEAT_THRESHOLD[crop]
    cold_t = COLD_THRESHOLD[crop]
    w["is_rain"] = w["rain_mm"] >= 1.0
    w["is_heavy"] = w["rain_mm"] >= 50.0
    w["is_heat"] = w["tmax"] >= heat_t
    w["is_cold"] = w["tmin"] <= cold_t
    w["is_humid_cool"] = (w["tmin"].between(10, 20)) & (w["rh_mean"] >= 90)

    fw = _flowering_window(crop, harvest_year)
    if fw:
        w["in_flower"] = (w["date"] >= pd.Timestamp(fw[0])) & (w["date"] <= pd.Timestamp(fw[1]))
    else:
        w["in_flower"] = False
    w["is_flower_heat"] = w["in_flower"] & w["is_heat"]

    g = w.sort_values("date").groupby("district", sort=True)
    out = pd.DataFrame(
        {
            "rain_total": g["rain_mm"].sum(),
            "rain_days": g["is_rain"].sum(),
            "heavy_rain_days": g["is_heavy"].sum(),
            "tmax_mean": g["tmax"].mean(),
            "tmin_mean": g["tmin"].mean(),
            "heat_days": g["is_heat"].sum(),
            "cold_days": g["is_cold"].sum(),
            "flower_heat_days": g["is_flower_heat"].sum(),
            "humid_cool_days": g["is_humid_cool"].sum(),
            "et0_total": g["et0_mm"].sum(),
            "sm_mean": g["soil_moisture"].mean(),
            "max_dry_spell": g["rain_mm"].apply(lambda s: _max_dry_spell(s.to_numpy())),
            "n_days": g.size(),
        }
    )
    out["water_balance"] = out["rain_total"] - out["et0_total"]
    out = out.reset_index()
    for col in ["rain_days", "heavy_rain_days", "heat_days", "cold_days", "flower_heat_days", "humid_cool_days"]:
        out[col] = out[col].astype(int)
    return out
