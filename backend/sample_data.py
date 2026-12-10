"""Generate a realistic *synthetic* dataset so the app runs out of the box (no internet needed).

Everything produced here is marked `source = "synthetic"`. Replace it with real data:
  * weather  -> `python scripts/run_etl.py` (Open-Meteo, free, no key)
  * yields   -> put BBS figures in data/raw/yields.csv (see data/raw/README.md)
  * prices   -> put DAM / TCB prices in data/raw/prices.csv
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from .config import SETTINGS
from .crop_calendar import season_bounds
from .districts import CROPS, DISTRICTS
from .features import season_features

RNG_SEED = 42
START_DATE = date(2012, 1, 1)
FORECAST_DAYS = 16

# Monthly climatology (Jan..Dec), roughly central Bangladesh
_TMAX = [25.0, 28.5, 32.5, 34.0, 33.8, 32.3, 31.3, 31.6, 31.6, 31.0, 29.3, 26.3]
_TMIN = [12.5, 15.5, 20.0, 23.3, 24.8, 26.0, 26.1, 26.2, 25.8, 23.6, 18.6, 14.0]
_RAIN_MONTH = [8, 25, 55, 130, 270, 420, 430, 350, 300, 160, 30, 10]  # mm / month
_WET_PROB = [0.05, 0.10, 0.18, 0.35, 0.55, 0.72, 0.78, 0.74, 0.65, 0.40, 0.08, 0.04]
_RH = [72, 64, 62, 71, 78, 85, 87, 86, 85, 80, 76, 74]
_ET0 = [2.5, 3.3, 4.4, 5.1, 4.9, 3.9, 3.6, 3.7, 3.6, 3.4, 2.9, 2.4]
_DAYS_IN_MONTH = [31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]

_RAIN_FACTOR_BY_DIVISION = {
    "Dhaka": 0.95, "Chattogram": 1.35, "Rajshahi": 0.72, "Khulna": 0.85,
    "Barishal": 1.10, "Sylhet": 1.75, "Rangpur": 1.05, "Mymensingh": 1.20,
}
_RAIN_FACTOR_DISTRICT = {"Cox's Bazar": 1.6, "Sunamganj": 1.9, "Sylhet": 1.85, "Bandarban": 1.3, "Chapai Nawabganj": 0.65}

# Typical yields (t/ha) — synthetic baselines in a plausible range
BASE_YIELD = {
    "boro": 4.2, "aman": 2.6, "aus": 2.4, "wheat": 3.3, "potato": 21.0, "jute": 2.1, "maize": 7.4, "mustard": 1.4,
}
# Relative area weight by division (who grows what)
AREA_WEIGHT = {
    "boro": {"Sylhet": 1.4, "Mymensingh": 1.4, "Rajshahi": 1.3, "Rangpur": 1.2, "Dhaka": 1.0, "Khulna": 0.9, "Chattogram": 0.8, "Barishal": 0.5},
    "aman": {"Rangpur": 1.3, "Rajshahi": 1.2, "Barishal": 1.2, "Mymensingh": 1.0, "Khulna": 1.0, "Chattogram": 1.0, "Dhaka": 0.8, "Sylhet": 0.7},
    "aus": {"Chattogram": 1.4, "Barishal": 1.2, "Khulna": 1.1, "Rajshahi": 0.9, "Dhaka": 0.8, "Sylhet": 0.8, "Rangpur": 0.6, "Mymensingh": 0.6},
    "wheat": {"Rajshahi": 2.0, "Rangpur": 1.8, "Khulna": 1.3, "Dhaka": 0.8, "Mymensingh": 0.4, "Barishal": 0.2, "Chattogram": 0.1, "Sylhet": 0.1},
    "potato": {"Rangpur": 1.8, "Rajshahi": 1.8, "Dhaka": 1.2, "Khulna": 0.6, "Mymensingh": 0.6, "Chattogram": 0.5, "Barishal": 0.3, "Sylhet": 0.3},
    "jute": {"Dhaka": 1.8, "Khulna": 1.6, "Rajshahi": 1.1, "Rangpur": 1.0, "Mymensingh": 0.6, "Barishal": 0.2, "Chattogram": 0.1, "Sylhet": 0.1},
    "maize": {"Rangpur": 2.2, "Khulna": 1.5, "Rajshahi": 1.3, "Dhaka": 0.7, "Mymensingh": 0.4, "Chattogram": 0.3, "Barishal": 0.2, "Sylhet": 0.2},
    "mustard": {"Dhaka": 1.6, "Rajshahi": 1.4, "Mymensingh": 1.2, "Rangpur": 1.0, "Khulna": 1.0, "Sylhet": 0.6, "Chattogram": 0.4, "Barishal": 0.4},
}
BASE_AREA_HA = {  # typical district area at weight 1.0
    "boro": 75000, "aman": 85000, "aus": 18000, "wheat": 9000, "potato": 9000, "jute": 11000, "maize": 9000, "mustard": 9000,
}

# Commodity prices (Tk/kg, synthetic) — rice seasons share one commodity
COMMODITY_OF_CROP = {
    "boro": "rice", "aman": "rice", "aus": "rice", "wheat": "wheat", "potato": "potato",
    "jute": "jute", "maize": "maize", "mustard": "mustard",
}
_PRICE_BASE_2018 = {"rice": 35.0, "wheat": 30.0, "potato": 20.0, "jute": 55.0, "maize": 21.0, "mustard": 70.0}
# multiplicative seasonal pattern by month (Jan..Dec)
_PRICE_SEASON = {
    "rice":    [1.00, 1.01, 1.02, 1.03, 0.97, 0.96, 0.99, 1.01, 1.03, 1.04, 1.01, 0.97],
    "wheat":   [1.02, 1.02, 0.99, 0.95, 0.96, 0.98, 1.00, 1.01, 1.02, 1.03, 1.02, 1.01],
    "potato":  [0.85, 0.75, 0.70, 0.78, 0.88, 0.98, 1.05, 1.12, 1.22, 1.35, 1.30, 1.05],
    "jute":    [1.04, 1.05, 1.06, 1.06, 1.05, 1.03, 0.97, 0.92, 0.93, 0.97, 1.00, 1.02],
    "maize":   [1.03, 1.04, 1.05, 1.02, 0.92, 0.93, 0.97, 1.00, 1.01, 1.02, 1.02, 1.03],
    "mustard": [1.00, 0.95, 0.92, 0.95, 0.98, 1.00, 1.02, 1.03, 1.04, 1.05, 1.04, 1.02],
}
_MARKET_OFFSET = {
    "National average": 1.00, "Dhaka": 1.05, "Chattogram": 1.04, "Sylhet": 1.03, "Khulna": 0.99,
    "Barishal": 1.01, "Rajshahi": 0.96, "Rangpur": 0.95, "Mymensingh": 0.98,
}


def _clim(values: list[float], doy: np.ndarray) -> np.ndarray:
    """Smooth daily climatology from 12 mid-month values (cyclic interpolation)."""
    mids = np.cumsum([0] + _DAYS_IN_MONTH[:-1]) + np.array(_DAYS_IN_MONTH) / 2
    xs = np.concatenate([mids - 365.25, mids, mids + 365.25])
    ys = np.concatenate([values, values, values])
    return np.interp(doy, xs, ys)


def _ar1(rng, n: int, phi: float, sd: float) -> np.ndarray:
    eps = rng.normal(0, sd * np.sqrt(1 - phi**2), n)
    out = np.empty(n)
    out[0] = rng.normal(0, sd)
    for i in range(1, n):
        out[i] = phi * out[i - 1] + eps[i]
    return out


def generate_weather(today: date, rng: np.random.Generator) -> pd.DataFrame:
    end = today + timedelta(days=FORECAST_DAYS)
    dates = pd.date_range(START_DATE, end, freq="D")
    n = len(dates)
    doy = dates.dayofyear.to_numpy().astype(float)
    month = dates.month.to_numpy()
    years = dates.year.to_numpy()
    uniq_years = np.unique(years)

    tmax_c, tmin_c = _clim(_TMAX, doy), _clim(_TMIN, doy)
    rain_daily_mean = _clim([r / d for r, d in zip(_RAIN_MONTH, _DAYS_IN_MONTH)], doy)
    wet_p = _clim(_WET_PROB, doy)
    rh_c, et0_c = _clim(_RH, doy), _clim(_ET0, doy)
    winter = np.isin(month, [11, 12, 1, 2]).astype(float)
    premonsoon = np.isin(month, [3, 4, 5]).astype(float)

    # National-scale yearly anomalies (shared, so districts co-vary like real weather)
    nat_temp = dict(zip(uniq_years, rng.normal(0, 0.5, len(uniq_years))))
    nat_rain = dict(zip(uniq_years, rng.lognormal(0, 0.15, len(uniq_years))))
    nat_daily_t = _ar1(rng, n, 0.8, 1.2)

    frames = []
    for d in DISTRICTS:
        lat, lon = d["lat"], d["lon"]
        north = lat - 23.7
        west = max(0.0, 89.6 - lon)
        coastal = max(0.0, 22.9 - lat)

        t_year = np.array([nat_temp[y] for y in years]) + rng.normal(0, 0.2)
        local_t = _ar1(rng, n, 0.6, 0.8)
        tmax = (
            tmax_c - north * 0.9 * winter + west * 1.1 * premonsoon - coastal * 0.8 * premonsoon
            + t_year + 0.7 * nat_daily_t + local_t
        )
        tmin = tmin_c - north * 1.7 * winter + coastal * 0.8 * winter + t_year + 0.6 * nat_daily_t + 0.8 * local_t
        tmin = np.minimum(tmin, tmax - 3.0)

        rain_factor = _RAIN_FACTOR_DISTRICT.get(d["name"], _RAIN_FACTOR_BY_DIVISION[d["division"]])
        year_mult = np.array([nat_rain[y] for y in years]) * rng.lognormal(0, 0.08)
        p = np.clip(wet_p * (0.85 + 0.15 * rain_factor), 0.01, 0.92)
        wet = rng.random(n) < p
        amount = rain_daily_mean * rain_factor * year_mult / p * rng.gamma(0.75, 1 / 0.75, n)
        rain = np.where(wet, amount, 0.0)
        rain = np.round(np.clip(rain, 0, 400), 1)

        # rainy days are cooler; dry pre-monsoon days hotter
        tmax = tmax - np.where(rain > 10, 1.5, 0.0) + np.where((rain == 0) & (premonsoon > 0), 0.4, 0.0)
        rh = np.clip(rh_c + np.where(rain > 1, 8, -2) + rng.normal(0, 4, n) + coastal * 3, 35, 100)
        et0 = np.clip(et0_c * (1 + 0.04 * (tmax - tmax_c)) * np.where(rain > 5, 0.7, 1.05), 0.6, 8.0)

        sm = np.empty(n)
        level = 0.30
        for i in range(n):
            level = level + (rain[i] * 0.7 - et0[i] * 0.85) / 320.0
            level = min(max(level, 0.12), 0.48)
            sm[i] = level

        frames.append(
            pd.DataFrame(
                {
                    "district": d["name"],
                    "division": d["division"],
                    "date": dates.date,
                    "tmax": np.round(tmax, 1),
                    "tmin": np.round(tmin, 1),
                    "rain_mm": rain,
                    "rh_mean": np.round(rh, 0),
                    "et0_mm": np.round(et0, 2),
                    "soil_moisture": np.round(sm, 3),
                    "is_forecast": dates.date > today,
                    "source": "synthetic",
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _yield_effect(crop: str, f: pd.DataFrame, clim: pd.DataFrame) -> np.ndarray:
    """Weather impact multiplier (≈0.7–1.1) from season features. Mirrors real agronomic stresses."""
    rain_ratio = (f["rain_total"] / clim["rain_total"].clip(lower=1)).clip(0, 3).to_numpy()
    eff = np.ones(len(f))
    if crop == "boro":
        eff -= 0.018 * f["flower_heat_days"].to_numpy() + 0.004 * f["cold_days"].to_numpy()
        eff -= 0.02 * f["heavy_rain_days"].to_numpy() * 0.5
    elif crop in ("aman", "aus"):
        eff -= 0.25 * np.clip(0.85 - rain_ratio, 0, None) + 0.025 * f["heavy_rain_days"].to_numpy() * 0.4
        eff -= 0.01 * f["flower_heat_days"].to_numpy()
    elif crop == "wheat":
        eff -= 0.015 * f["flower_heat_days"].to_numpy() + 0.0015 * f["heat_days"].to_numpy()
        eff -= 0.003 * f["max_dry_spell"].clip(lower=45).sub(45).to_numpy()
    elif crop == "potato":
        eff -= 0.012 * f["humid_cool_days"].to_numpy() + 0.008 * f["heavy_rain_days"].to_numpy()
    elif crop == "jute":
        eff -= 0.3 * np.clip(0.8 - rain_ratio, 0, None) + 0.004 * f["heat_days"].to_numpy()
    elif crop == "maize":
        eff -= 0.012 * f["flower_heat_days"].to_numpy() + 0.004 * f["heat_days"].to_numpy()
    elif crop == "mustard":
        eff -= 0.012 * f["rain_days"].to_numpy() + 0.006 * f["humid_cool_days"].to_numpy()
    return np.clip(eff, 0.55, 1.12)


def generate_yields(weather: pd.DataFrame, today: date, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    dist_factor = {(c, d["name"]): rng.normal(1.0, 0.07) for c in CROPS for d in DISTRICTS}
    area_noise = {(c, d["name"]): rng.lognormal(0, 0.35) for c in CROPS for d in DISTRICTS}
    div_of = {d["name"]: d["division"] for d in DISTRICTS}
    first_day = pd.to_datetime(weather["date"]).min().date()
    for crop in CROPS:
        feats = {}
        for hy in range(first_day.year, today.year + 1):
            start, end = season_bounds(crop, hy)
            if start < first_day or end >= today:  # need full weather coverage; only completed seasons
                continue
            f = season_features(weather, crop, hy)
            if not f.empty:
                feats[hy] = f
        if not feats:
            continue
        clim = pd.concat(feats.values()).groupby("district")[["rain_total"]].mean()
        for hy, f in feats.items():
            f = f.set_index("district")
            eff = _yield_effect(crop, f.reset_index(), clim.loc[f.index].reset_index())
            trend = 1 + 0.012 * (hy - 2013)
            for i, district in enumerate(f.index):
                y = BASE_YIELD[crop] * dist_factor[(crop, district)] * trend * eff[i] * rng.normal(1, 0.03)
                area = (
                    BASE_AREA_HA[crop] * AREA_WEIGHT[crop][div_of[district]] * area_noise[(crop, district)]
                    * (1 + 0.005 * (hy - 2013)) * rng.normal(1, 0.04)
                )
                rows.append(
                    {
                        "district": district,
                        "division": div_of[district],
                        "crop": crop,
                        "year": hy,
                        "area_ha": round(max(area, 50.0), 0),
                        "yield_t_ha": round(y, 3),
                        "production_t": round(max(area, 50.0) * y, 0),
                        "source": "synthetic",
                    }
                )
    return pd.DataFrame(rows)


def generate_prices(today: date, rng: np.random.Generator) -> pd.DataFrame:
    dates = pd.date_range("2018-01-01", today, freq="D")
    n = len(dates)
    years_since = ((dates - pd.Timestamp("2018-01-01")).days / 365.25).to_numpy()
    month_idx = dates.month.to_numpy() - 1
    frames = []
    for com, base in _PRICE_BASE_2018.items():
        inflation = (1.065) ** years_since
        season = np.array(_PRICE_SEASON[com])[month_idx]
        vol = 0.06 if com == "potato" else 0.025
        shock = np.exp(_ar1(rng, n, 0.985, vol * 2.2))
        national = base * inflation * season * shock
        for market, off in _MARKET_OFFSET.items():
            local = national * off * np.exp(_ar1(rng, n, 0.9, 0.012))
            frames.append(
                pd.DataFrame(
                    {
                        "commodity": com,
                        "market": market,
                        "date": dates.date,
                        "price_tk_kg": np.round(local, 2),
                        "source": "synthetic",
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


def generate_all(today: date | None = None, verbose: bool = True) -> dict[str, int]:
    """Create weather, yields and prices Parquet files under data/processed/."""
    today = today or date.today()
    rng = np.random.default_rng(RNG_SEED)
    SETTINGS.processed_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        print("Generating synthetic weather for 64 districts ...")
    weather = generate_weather(today, rng)
    weather.to_parquet(SETTINGS.weather_path, index=False)

    if verbose:
        print("Generating synthetic crop yields ...")
    yields = generate_yields(weather, today, rng)
    yields.to_parquet(SETTINGS.yields_path, index=False)

    if verbose:
        print("Generating synthetic market prices ...")
    prices = generate_prices(today, rng)
    prices.to_parquet(SETTINGS.prices_path, index=False)

    counts = {"weather_rows": len(weather), "yield_rows": len(yields), "price_rows": len(prices)}
    if verbose:
        print("Done:", counts)
    return counts


def regenerate_synthetic_yields(verbose: bool = True) -> int:
    """Rebuild the *synthetic* yield rows from the weather currently on disk (keeps imported real yields)."""
    if not SETTINGS.yields_path.exists() or not SETTINGS.weather_path.exists():
        return 0
    yields = pd.read_parquet(SETTINGS.yields_path)
    synthetic_crops = sorted(yields.loc[yields["source"] == "synthetic", "crop"].unique())
    if not synthetic_crops:
        return 0
    weather = pd.read_parquet(SETTINGS.weather_path)
    weather = weather[~weather["is_forecast"]]
    today = pd.to_datetime(weather["date"]).max().date()
    new = generate_yields(weather, today, np.random.default_rng(RNG_SEED))
    new = new[new["crop"].isin(synthetic_crops)]
    keep = yields[yields["source"] != "synthetic"]
    pd.concat([keep, new], ignore_index=True).to_parquet(SETTINGS.yields_path, index=False)
    if verbose:
        print(f"[data] Rebuilt {len(new):,} demo yield rows on the current weather for {synthetic_crops}")
    return len(new)
