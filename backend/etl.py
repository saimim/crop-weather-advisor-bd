"""ETL: fetch real weather from Open-Meteo, import yield/price CSVs, and write the Parquet store.

Open-Meteo is free for non-commercial use and needs no API key.
  * Forecast API (recent past + 16-day forecast): https://api.open-meteo.com/v1/forecast
  * Historical archive (ERA5 reanalysis):          https://archive-api.open-meteo.com/v1/archive
"""

from __future__ import annotations

import json
import time
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from .config import SETTINGS
from .districts import CROPS, DISTRICT_BY_NAME, DISTRICTS, resolve_crop, resolve_district

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
TZ = "Asia/Dhaka"
DAILY_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "et0_fao_evapotranspiration",
    "relative_humidity_2m_mean",
]
OPTIONAL_VARS = {"relative_humidity_2m_mean"}
RENAME = {
    "temperature_2m_max": "tmax",
    "temperature_2m_min": "tmin",
    "precipitation_sum": "rain_mm",
    "et0_fao_evapotranspiration": "et0_mm",
    "relative_humidity_2m_mean": "rh_mean",
}
WEATHER_COLUMNS = [
    "district", "division", "date", "tmax", "tmin", "rain_mm", "rh_mean", "et0_mm",
    "soil_moisture", "is_forecast", "source",
]


def _log(msg: str) -> None:
    print(f"[etl] {msg}", flush=True)


class _RateLimiter:
    """Keeps Open-Meteo's free limits (600 calls/min, 5,000/hour, 10,000/day).

    Open-Meteo weights each request: locations x (days / 14) x (variables / 10).
    Long histories for many districts therefore count as thousands of calls.
    Budgets are kept a little below the official limits.
    """

    PER_MIN, PER_HOUR = 540.0, 4700.0

    def __init__(self) -> None:
        self.log: list[tuple[float, float]] = []  # (timestamp, weight)
        self.total = 0.0

    @staticmethod
    def weight(n_locations: int, n_days: int, n_vars: int) -> float:
        return n_locations * max(1.0, n_days / 14) * max(0.5, n_vars / 10)

    def _used(self, window: float, now: float) -> float:
        return sum(w for t, w in self.log if now - t < window)

    def wait(self, w: float) -> None:
        while True:
            now = time.time()
            self.log = [(t, x) for t, x in self.log if now - t < 3600]
            if self._used(60, now) + w <= self.PER_MIN or not self._used(60, now):
                if self._used(3600, now) + w <= self.PER_HOUR or not self._used(3600, now):
                    self.log.append((now, w))
                    self.total += w
                    return
                oldest = min(t for t, _ in self.log)
                pause = max(5.0, 3600 - (now - oldest) + 1)
                _log(f"hourly API budget reached; waiting {pause / 60:.0f} min (Open-Meteo free limit) ...")
            else:
                oldest = min(t for t, _ in self.log if now - t < 60)
                pause = max(1.0, 60 - (now - oldest) + 1)
            time.sleep(pause)


LIMITER = _RateLimiter()


def _days_in_request(params: dict) -> int:
    if "start_date" in params:
        return (date.fromisoformat(params["end_date"]) - date.fromisoformat(params["start_date"])).days + 1
    return int(params.get("past_days", 0)) + int(params.get("forecast_days", 7))


# On a server (Render build, app wake-up) never wait for Open-Meteo: a shared server address is
# often rate-limited, and long retry waits would stall the deploy. Keep the existing data instead.
FAST_FAIL = False


def _get(url: str, params: dict, retries: int = 5) -> list[dict]:
    """GET with retries. Drops optional variables if the API rejects them."""
    params = dict(params)
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=20 if FAST_FAIL else 60)
        except requests.RequestException as exc:
            if FAST_FAIL:
                raise RuntimeError(f"Open-Meteo not reachable ({exc.__class__.__name__})") from exc
            wait = 3 * (attempt + 1)
            _log(f"network error ({exc.__class__.__name__}); retrying in {wait}s")
            time.sleep(wait)
            continue
        if r.status_code == 200:
            data = r.json()
            return data if isinstance(data, list) else [data]
        if r.status_code == 400 and "daily" in params:
            reason = r.text[:200]
            daily = params["daily"].split(",")
            reduced = [v for v in daily if v not in OPTIONAL_VARS]
            if len(reduced) < len(daily):
                _log(f"API rejected a variable ({reason}); retrying without optional ones")
                params["daily"] = ",".join(reduced)
                continue
            raise RuntimeError(f"Open-Meteo error 400: {reason}")
        if r.status_code == 429:
            if FAST_FAIL:
                raise RuntimeError("Open-Meteo rate limit reached (HTTP 429)")
            wait = 65 * (attempt + 1)
            _log(f"rate limited by Open-Meteo; waiting {wait}s")
            time.sleep(wait)
            continue
        raise RuntimeError(f"Open-Meteo HTTP {r.status_code}: {r.text[:200]}")
    raise RuntimeError("Open-Meteo request failed after retries")


def _fetch_locations(url: str, districts: list[dict], extra: dict, batch: int, pause: float) -> pd.DataFrame:
    frames = []
    for i in range(0, len(districts), batch):
        chunk = districts[i : i + batch]
        params = {
            "latitude": ",".join(str(d["lat"]) for d in chunk),
            "longitude": ",".join(str(d["lon"]) for d in chunk),
            "daily": ",".join(DAILY_VARS),
            "timezone": TZ,
            **extra,
        }
        LIMITER.wait(LIMITER.weight(len(chunk), _days_in_request(params), len(DAILY_VARS)))
        results = _get(url, params)
        for d, res in zip(chunk, results):
            daily = res.get("daily") or {}
            if not daily.get("time"):
                continue
            df = pd.DataFrame(daily).rename(columns={"time": "date", **RENAME})
            df["district"] = d["name"]
            df["division"] = d["division"]
            frames.append(df)
        _log(f"  {min(i + batch, len(districts))}/{len(districts)} districts (API weight used so far ≈ {LIMITER.total:,.0f})")
        time.sleep(pause)
    if not frames:
        return pd.DataFrame(columns=WEATHER_COLUMNS)
    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"]).dt.date
    if "rh_mean" not in out:
        out["rh_mean"] = np.nan
    return out


def fetch_forecast(past_days: int = 92, forecast_days: int = 16) -> pd.DataFrame:
    """Recent observed days + 16-day forecast for all 64 districts."""
    _log(f"Fetching Open-Meteo forecast (past {past_days} days + {forecast_days} days ahead) ...")
    df = _fetch_locations(
        FORECAST_URL, DISTRICTS, {"past_days": past_days, "forecast_days": forecast_days}, batch=16, pause=1.0
    )
    today = datetime.now(ZoneInfo(TZ)).date()
    df["is_forecast"] = df["date"] > today
    df["source"] = "open-meteo"
    return df


def fetch_history(start: date, end: date) -> pd.DataFrame:
    """Historical daily weather (ERA5 archive) in yearly chunks to keep requests small."""
    _log(f"Fetching Open-Meteo history {start} -> {end} (this can take a few minutes) ...")
    frames = []
    y = start.year
    while y <= end.year:
        s = max(start, date(y, 1, 1))
        e = min(end, date(y + 1, 12, 31))
        _log(f" period {s} -> {e}")
        frames.append(
            _fetch_locations(
                ARCHIVE_URL, DISTRICTS, {"start_date": s.isoformat(), "end_date": e.isoformat()}, batch=8, pause=2.0
            )
        )
        y += 2
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=WEATHER_COLUMNS)
    df["is_forecast"] = False
    df["source"] = "open-meteo-archive"
    return df


def estimate_soil_moisture(df: pd.DataFrame) -> pd.DataFrame:
    """Simple daily bucket model (m³/m³ index, 0.12–0.48) from rain and ET0 — same as the sample data."""
    df = df.sort_values(["district", "date"]).copy()
    out = np.empty(len(df))
    pos = 0
    for _, g in df.groupby("district", sort=False):
        rain = g["rain_mm"].fillna(0).to_numpy()
        et0 = g["et0_mm"].fillna(3.0).to_numpy()
        level = 0.30
        for i in range(len(g)):
            level = min(max(level + (rain[i] * 0.7 - et0[i] * 0.85) / 320.0, 0.12), 0.48)
            out[pos + i] = level
        pos += len(g)
    df["soil_moisture"] = np.round(out, 3)
    return df


def _fill_missing(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ["tmax", "tmin", "rain_mm", "et0_mm", "rh_mean"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["rain_mm"] = df["rain_mm"].fillna(0.0)
    # Relative humidity may be missing on older API versions: estimate from temperature spread
    est_rh = (100 - 4.5 * (df["tmax"] - df["tmin"])).clip(40, 98)
    df["rh_mean"] = df["rh_mean"].fillna(est_rh).round(0)
    df[["tmax", "tmin", "et0_mm"]] = df.groupby("district")[["tmax", "tmin", "et0_mm"]].transform(
        lambda s: s.interpolate(limit_direction="both")
    )
    return df


DEFAULT_HISTORY_YEARS = 5  # ≈4,200 weighted API calls: fits Open-Meteo's free hourly budget in one run


def weather_is_real() -> bool:
    if not SETTINGS.weather_path.exists():
        return False
    src = pd.read_parquet(SETTINGS.weather_path, columns=["source"])["source"]
    return not (src == "synthetic").any()


def refresh_weather(
    history_years: int | None = None, past_days: int = 92, allow_auto_history: bool = True
) -> pd.DataFrame | None:
    """Fetch real weather and merge it into data/processed/weather_daily.parquet.

    * Existing real data  -> only the recent 92 days + 16-day forecast are fetched and merged (cheap).
    * Existing demo data  -> `DEFAULT_HISTORY_YEARS` of history are fetched to replace it, so synthetic
      and real weather are never mixed (skipped when `allow_auto_history=False`, e.g. on a server).
    * `history_years=N`   -> rebuild with N years of history.
    """
    existing = pd.read_parquet(SETTINGS.weather_path) if SETTINGS.weather_path.exists() else pd.DataFrame()
    has_synthetic = existing.empty or (existing["source"] == "synthetic").any()
    if has_synthetic and history_years is None:
        if not allow_auto_history:
            _log("Weather is demo data; skipping refresh (run scripts/run_etl.py on your PC to download real history).")
            return None
        history_years = DEFAULT_HISTORY_YEARS
        _log(f"Weather is demo data -> downloading {history_years} years of real history to replace it.")

    recent = fetch_forecast(past_days=past_days)
    parts = [recent]
    if history_years:
        first_recent = min(recent["date"])
        hist_end = first_recent - timedelta(days=1)
        hist_start = hist_end - timedelta(days=int(365.25 * history_years))
        w = LIMITER.weight(len(DISTRICTS), (hist_end - hist_start).days, len(DAILY_VARS))
        _log(f"History {hist_start} -> {hist_end} counts as ≈{w:,.0f} Open-Meteo API calls "
             f"(free limit 5,000/hour, 10,000/day){' — this will pause for the hourly limit' if w > 4500 else ''}.")
        parts.append(fetch_history(hist_start, hist_end))
        existing = pd.DataFrame()  # replace entirely
    elif not existing.empty:
        existing["date"] = pd.to_datetime(existing["date"]).dt.date
        existing = existing[~existing["is_forecast"]]  # old forecasts are stale
        keys = set(zip(recent["district"], recent["date"]))
        existing = existing[[k not in keys for k in zip(existing["district"], existing["date"])]]
        parts.append(existing)

    merged = pd.concat([p for p in parts if not p.empty], ignore_index=True)
    # Cleaning steps (Task A3): date parsing, name standardisation, duplicates, physical ranges
    from .quality import clean_weather

    merged, clean_log = clean_weather(merged)
    _log(f"Cleaning: {clean_log}")
    (SETTINGS.processed_dir / "cleaning_log.json").write_text(json.dumps(clean_log, indent=2))
    merged = _fill_missing(merged)
    merged = estimate_soil_moisture(merged)
    merged = merged[WEATHER_COLUMNS].sort_values(["district", "date"]).reset_index(drop=True)

    SETTINGS.processed_dir.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(SETTINGS.weather_path, index=False)
    _log(f"Saved {len(merged):,} weather rows -> {SETTINGS.weather_path}")

    if history_years:
        # Demo yields were generated from demo weather; rebuild them on the real weather so the
        # yield model learns a consistent relationship until real BBS yields are imported.
        from .sample_data import regenerate_synthetic_yields

        regenerate_synthetic_yields()
    return merged


# ---------------------------------------------------------------------------
# CSV imports for real yields and prices
# ---------------------------------------------------------------------------
def import_yields_csv(path=None) -> int:
    """Import data/raw/yields.csv (columns: district, crop, year, area_ha, production_t[, yield_t_ha])."""
    path = path or SETTINGS.raw_dir / "yields.csv"
    if not path.exists():
        _log(f"No yields CSV at {path} (skipping)")
        return 0
    raw = pd.read_csv(path)
    raw.columns = [c.strip().lower() for c in raw.columns]
    need = {"district", "crop", "year"}
    if not need.issubset(raw.columns):
        raise ValueError(f"yields.csv needs columns {sorted(need)} + area_ha/production_t or yield_t_ha")

    raw["district"] = raw["district"].map(resolve_district)
    raw["crop"] = raw["crop"].map(lambda c: str(c).strip().lower() if str(c).strip().lower() in CROPS else resolve_crop(str(c)))
    bad = raw[raw["district"].isna() | raw["crop"].isna()]
    if len(bad):
        _log(f"Skipping {len(bad)} rows with unknown district/crop, e.g. {bad.head(3).to_dict('records')}")
    raw = raw.dropna(subset=["district", "crop"])
    if "yield_t_ha" not in raw:
        raw["yield_t_ha"] = raw["production_t"] / raw["area_ha"]
    if "production_t" not in raw:
        raw["production_t"] = raw["yield_t_ha"] * raw.get("area_ha", np.nan)
    if "area_ha" not in raw:
        raw["area_ha"] = raw["production_t"] / raw["yield_t_ha"]
    raw["division"] = raw["district"].map(lambda d: DISTRICT_BY_NAME[d]["division"])
    raw["year"] = raw["year"].astype(int)
    raw["source"] = "bbs-csv"
    cols = ["district", "division", "crop", "year", "area_ha", "yield_t_ha", "production_t", "source"]
    raw = raw[cols]

    existing = pd.read_parquet(SETTINGS.yields_path) if SETTINGS.yields_path.exists() else pd.DataFrame(columns=cols)
    existing = existing[~existing["crop"].isin(raw["crop"].unique())]  # real data replaces those crops
    out = pd.concat([raw, existing], ignore_index=True)
    out.to_parquet(SETTINGS.yields_path, index=False)
    _log(f"Imported {len(raw):,} yield rows for crops {sorted(raw['crop'].unique())}")
    return len(raw)


def import_prices_csv(path=None) -> int:
    """Import data/raw/prices.csv (columns: commodity, market, date, price_tk_kg)."""
    path = path or SETTINGS.raw_dir / "prices.csv"
    if not path.exists():
        _log(f"No prices CSV at {path} (skipping)")
        return 0
    raw = pd.read_csv(path)
    raw.columns = [c.strip().lower() for c in raw.columns]
    need = {"commodity", "market", "date", "price_tk_kg"}
    if not need.issubset(raw.columns):
        raise ValueError(f"prices.csv needs columns {sorted(need)}")
    raw["commodity"] = raw["commodity"].str.strip().str.lower()
    raw["date"] = pd.to_datetime(raw["date"]).dt.date
    raw["source"] = "dam-csv"
    raw = raw[["commodity", "market", "date", "price_tk_kg", "source"]]
    existing = pd.read_parquet(SETTINGS.prices_path) if SETTINGS.prices_path.exists() else pd.DataFrame(columns=raw.columns)
    existing = existing[~existing["commodity"].isin(raw["commodity"].unique())]
    pd.concat([raw, existing], ignore_index=True).to_parquet(SETTINGS.prices_path, index=False)
    _log(f"Imported {len(raw):,} price rows for {sorted(raw['commodity'].unique())}")
    return len(raw)


def nightly_job() -> None:
    """Refresh recent weather + forecast, then reload the in-memory store (scheduler / app wake-up)."""
    global FAST_FAIL
    from .data_store import STORE

    FAST_FAIL = True  # background refresh on a server: skip quickly if Open-Meteo is busy
    try:
        if refresh_weather(allow_auto_history=False) is not None:
            STORE.reload()
            from . import yield_model

            yield_model.clear_cache()
    except Exception as exc:  # never crash the web app
        _log(f"Nightly refresh failed: {exc}")
