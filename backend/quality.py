"""Data quality profiling and cleaning (Task A3).

`profile()` reports missing-value percentages, duplicate rows, IQR outlier counts and column statistics.
`clean_weather()` applies the cleaning steps used by the ETL and returns a log of what was changed:

1. Date parsing and type casting (strings -> dates, numbers -> float).
2. Category standardisation (district / division names mapped to the official 64-district spelling).
3. Duplicate removal on (district, date).
4. Physical-range validation: negative rain set to 0, humidity clipped to 0–100 %, swapped tmax/tmin fixed,
   impossible temperatures (outside −5…50 °C for Bangladesh) set to missing and interpolated.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .districts import DISTRICT_BY_NAME, resolve_district

NUMERIC_WEATHER = ["tmax", "tmin", "rain_mm", "rh_mean", "et0_mm", "soil_moisture"]


def iqr_outliers(s: pd.Series, k: float = 1.5) -> tuple[int, float, float]:
    """Count of values outside [Q1 − k·IQR, Q3 + k·IQR]."""
    s = s.dropna()
    if s.empty:
        return 0, np.nan, np.nan
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - k * iqr, q3 + k * iqr
    return int(((s < lo) | (s > hi)).sum()), float(lo), float(hi)


def profile(df: pd.DataFrame, key: list[str] | None = None) -> dict:
    """Profile a DataFrame: missing %, duplicates (full rows and on `key`), IQR outliers, stats per column."""
    n = len(df)
    cols = []
    for c in df.columns:
        s = df[c]
        row = {
            "column": c,
            "dtype": str(s.dtype),
            "missing_pct": round(100 * s.isna().mean(), 2) if n else 0.0,
            "unique": int(s.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            out, lo, hi = iqr_outliers(s)
            row.update(
                {
                    "mean": round(float(s.mean()), 3),
                    "std": round(float(s.std()), 3),
                    "min": round(float(s.min()), 3),
                    "max": round(float(s.max()), 3),
                    "iqr_outliers": out,
                    "iqr_outlier_pct": round(100 * out / max(n, 1), 2),
                    "iqr_bounds": [round(lo, 2), round(hi, 2)],
                }
            )
        cols.append(row)
    return {
        "rows": n,
        "columns": len(df.columns),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_keys": int(df.duplicated(key).sum()) if key else None,
        "missing_cells_pct": round(float(100 * df.isna().to_numpy().mean()), 3) if n else 0.0,
        "column_stats": cols,
    }


def clean_weather(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Apply the weather cleaning steps. Returns (clean_df, log with counts per step)."""
    log: dict[str, int] = {}
    df = df.copy()

    # 1. date parsing / numeric casting
    before_na = df["date"].isna().sum()
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.date
    log["unparseable_dates_dropped"] = int(df["date"].isna().sum() - before_na)
    df = df.dropna(subset=["date"])
    for c in NUMERIC_WEATHER:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # 2. category standardisation
    original = df["district"].astype(str)
    df["district"] = original.map(lambda x: resolve_district(x) or x)
    log["district_names_standardised"] = int((df["district"] != original).sum())
    unknown = ~df["district"].isin(DISTRICT_BY_NAME)
    log["unknown_districts_dropped"] = int(unknown.sum())
    df = df[~unknown]
    df["division"] = df["district"].map(lambda d: DISTRICT_BY_NAME[d]["division"])

    # 3. duplicates
    dups = df.duplicated(["district", "date"], keep="first")
    log["duplicate_rows_removed"] = int(dups.sum())
    df = df[~dups]

    # 4. physical-range validation
    if "rain_mm" in df:
        neg = df["rain_mm"] < 0
        log["negative_rain_fixed"] = int(neg.sum())
        df.loc[neg, "rain_mm"] = 0.0
    if "rh_mean" in df:
        bad = (df["rh_mean"] < 0) | (df["rh_mean"] > 100)
        log["humidity_clipped"] = int(bad.sum())
        df["rh_mean"] = df["rh_mean"].clip(0, 100)
    swapped = df["tmax"] < df["tmin"]
    log["tmax_tmin_swapped"] = int(swapped.sum())
    df.loc[swapped, ["tmax", "tmin"]] = df.loc[swapped, ["tmin", "tmax"]].to_numpy()
    impossible = (df["tmax"] > 50) | (df["tmax"] < -5) | (df["tmin"] > 45) | (df["tmin"] < -5)
    log["impossible_temperatures_interpolated"] = int(impossible.sum())
    df.loc[impossible, ["tmax", "tmin"]] = np.nan
    df = df.sort_values(["district", "date"])
    df[["tmax", "tmin"]] = df.groupby("district")[["tmax", "tmin"]].transform(
        lambda s: s.interpolate(limit_direction="both")
    )
    return df.reset_index(drop=True), log


def quality_summary(store) -> dict:
    """Quality card numbers for the UI (observed weather only; forecasts are excluded)."""
    w = store.get_all_weather(observed_only=True)
    p = profile(w[["district", "date", *NUMERIC_WEATHER]], key=["district", "date"])
    by_col = {c["column"]: c for c in p["column_stats"]}
    return {
        "rows": p["rows"],
        "districts": int(w["district"].nunique()),
        "first_date": str(min(w["date"])),
        "last_date": str(max(w["date"])),
        "missing_cells_pct": p["missing_cells_pct"],
        "duplicate_keys": p["duplicate_keys"],
        "outliers": {c: by_col[c]["iqr_outliers"] for c in NUMERIC_WEATHER},
        "outlier_pct": {c: by_col[c]["iqr_outlier_pct"] for c in NUMERIC_WEATHER},
        "profile": p,
    }
