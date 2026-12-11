"""Yield-risk model: predicts this season's district yield from season weather.

Approach
--------
* Target = yield / district baseline (mean of *previous* years), so the model learns the
  weather effect, not which districts are generally good.
* Features = season weather aggregates (backend.features).
* One RandomForestRegressor per crop (scikit-learn). A gradient-boosting model is trained on the same
  split only for comparison; both scores are stored for the report.
* For the current season, the days we have not seen yet are filled with the weather of the
  last 5 years ("analog years"); the spread of those 5 predictions is the uncertainty range.
"""

from __future__ import annotations

import json
import threading
from datetime import date, timedelta

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

from .config import SETTINGS
from .crop_calendar import current_or_next_season, season_bounds
from .data_store import STORE
from .districts import CROPS, DISTRICT_BY_NAME
from .features import FEATURE_COLUMNS, season_features

FEATURE_LABELS = {
    "rain_total": ("Season rainfall", "মৌসুমের মোট বৃষ্টি"),
    "rain_days": ("Rainy days", "বৃষ্টির দিন"),
    "heavy_rain_days": ("Heavy-rain days (≥50 mm)", "ভারী বৃষ্টির দিন (≥৫০ মিমি)"),
    "tmax_mean": ("Mean max temperature", "গড় সর্বোচ্চ তাপমাত্রা"),
    "tmin_mean": ("Mean min temperature", "গড় সর্বনিম্ন তাপমাত্রা"),
    "heat_days": ("Heat-stress days", "তাপ-চাপের দিন"),
    "cold_days": ("Cold-stress days", "শীত-চাপের দিন"),
    "flower_heat_days": ("Heat days at flowering", "ফুল আসার সময় তাপ-চাপের দিন"),
    "humid_cool_days": ("Cool & humid days (disease risk)", "ঠান্ডা ও আর্দ্র দিন (রোগের ঝুঁকি)"),
    "et0_total": ("Evapotranspiration", "বাষ্পীভবন"),
    "water_balance": ("Water balance (rain − ET0)", "পানির ভারসাম্য (বৃষ্টি − বাষ্পীভবন)"),
    "sm_mean": ("Mean soil moisture", "গড় মাটির আর্দ্রতা"),
    "max_dry_spell": ("Longest dry spell (days)", "দীর্ঘতম শুষ্ক সময় (দিন)"),
}
ANALOG_YEARS = 5
_LOCK = threading.Lock()
_BUNDLE: dict | None = None
_PRED_CACHE: dict[tuple, tuple[pd.DataFrame, dict]] = {}


# ---------------------------------------------------------------------------- training
def _training_frame(weather: pd.DataFrame, yields: pd.DataFrame, crop: str) -> pd.DataFrame:
    y = yields[yields["crop"] == crop].copy()
    if y.empty:
        return pd.DataFrame()
    rows = []
    for hy in sorted(y["year"].unique()):
        start, end = season_bounds(crop, int(hy))
        if start < pd.to_datetime(weather["date"]).min().date():
            continue
        f = season_features(weather, crop, int(hy))
        if f.empty:
            continue
        f["year"] = int(hy)
        rows.append(f)
    if not rows:
        return pd.DataFrame()
    feats = pd.concat(rows, ignore_index=True)
    df = feats.merge(y[["district", "year", "yield_t_ha"]], on=["district", "year"], how="inner")
    df = df.sort_values(["district", "year"])
    overall = df["yield_t_ha"].mean()
    df["baseline"] = (
        df.groupby("district")["yield_t_ha"].transform(lambda s: s.shift(1).expanding().mean()).fillna(overall)
    )
    df["ratio"] = df["yield_t_ha"] / df["baseline"]
    return df


def train(verbose: bool = True) -> dict:
    """Train one model per crop and save to data/models/yield_model.joblib."""
    STORE.ensure_loaded()
    weather = STORE.get_all_weather(observed_only=True)
    yields = STORE.get_yields()
    bundle: dict = {"trained_on": str(STORE.reference_date), "crops": {}}
    summary = {}
    for crop in CROPS:
        df = _training_frame(weather, yields, crop)
        if len(df) < 60 or df["year"].nunique() < 4:
            if verbose:
                print(f"[model] {crop}: not enough data ({len(df)} rows) — skipped")
            continue
        years = sorted(df["year"].unique())
        test_years = years[-2:]
        train_df, test_df = df[~df["year"].isin(test_years)], df[df["year"].isin(test_years)]
        params = dict(n_estimators=120, max_depth=8, min_samples_leaf=5, max_features=0.6, random_state=0, n_jobs=1)

        m = RandomForestRegressor(**params).fit(train_df[FEATURE_COLUMNS], train_df["ratio"])
        gb = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=4, min_samples_leaf=20,
                                           random_state=0).fit(train_df[FEATURE_COLUMNS], train_df["ratio"])
        gb_pred = gb.predict(test_df[FEATURE_COLUMNS]) * test_df["baseline"]
        pred = m.predict(test_df[FEATURE_COLUMNS]) * test_df["baseline"]
        naive = test_df["baseline"]
        metrics = {
            "test_years": [int(t) for t in test_years],
            "mae_t_ha": round(float(mean_absolute_error(test_df["yield_t_ha"], pred)), 3),
            "mae_baseline_t_ha": round(float(mean_absolute_error(test_df["yield_t_ha"], naive)), 3),
            "mape_pct": round(float(np.mean(np.abs(pred - test_df["yield_t_ha"]) / test_df["yield_t_ha"]) * 100), 1),
            "r2": round(float(r2_score(test_df["yield_t_ha"], pred)), 3),
            "model": "RandomForestRegressor",
            "mae_gradient_boosting_t_ha": round(float(mean_absolute_error(test_df["yield_t_ha"], gb_pred)), 3),
            "n_train": int(len(train_df)),
            "n_test": int(len(test_df)),
        }
        from sklearn.inspection import permutation_importance  # only needed when training

        imp = permutation_importance(
            m, test_df[FEATURE_COLUMNS], test_df["ratio"], n_repeats=8, random_state=0, scoring="neg_mean_absolute_error"
        )
        importance = sorted(
            ({"feature": f, "importance": float(max(v, 0))} for f, v in zip(FEATURE_COLUMNS, imp.importances_mean)),
            key=lambda r: r["importance"],
            reverse=True,
        )
        final = RandomForestRegressor(**params).fit(df[FEATURE_COLUMNS], df["ratio"])
        baseline_now = df.groupby("district")["yield_t_ha"].apply(lambda s: s.tail(5).mean()).to_dict()
        feat_means = df[FEATURE_COLUMNS].mean().to_dict()
        feat_stds = df[FEATURE_COLUMNS].std().replace(0, 1).to_dict()
        bundle["crops"][crop] = {
            "model": final,
            "metrics": metrics,
            "importance": importance,
            "baseline_5yr": baseline_now,
            "feature_means": feat_means,
            "feature_stds": feat_stds,
        }
        summary[crop] = metrics
        if verbose:
            print(
                f"[model] {crop:8s} MAE {metrics['mae_t_ha']} t/ha (baseline {metrics['mae_baseline_t_ha']}), "
                f"R² {metrics['r2']}, MAPE {metrics['mape_pct']}%"
            )

    SETTINGS.models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, SETTINGS.model_path)
    (SETTINGS.models_dir / "yield_model_metrics.json").write_text(json.dumps(summary, indent=2))
    global _BUNDLE
    with _LOCK:
        _BUNDLE = bundle
        _PRED_CACHE.clear()
    return summary


def load_bundle() -> dict:
    global _BUNDLE
    with _LOCK:
        if _BUNDLE is not None:
            return _BUNDLE
    if SETTINGS.model_path.exists():
        try:
            b = joblib.load(SETTINGS.model_path)
            with _LOCK:
                _BUNDLE = b
            return b
        except Exception as exc:
            print(f"[model] Could not load model ({exc}); retraining")
    print("[model] No trained model found -> training now (first run) ...")
    train(verbose=True)
    return _BUNDLE or {"crops": {}}


# ---------------------------------------------------------------------------- prediction
def _shift_years(df: pd.DataFrame, years: int) -> pd.DataFrame:
    d = pd.to_datetime(df["date"])
    keep = ~((d.dt.month == 2) & (d.dt.day == 29))
    df = df[keep].copy()
    df["date"] = (pd.to_datetime(df["date"]) + pd.DateOffset(years=years)).dt.date
    return df


def predict_current(crop: str) -> tuple[pd.DataFrame, dict]:
    """Predicted yield for the current/upcoming season of `crop` for all districts."""
    STORE.ensure_loaded()
    ref = STORE.reference_date
    key = (crop, ref)
    hy, start, end, status = current_or_next_season(crop, ref)
    info = {"crop": crop, "harvest_year": hy, "start": start, "end": end, "status": status, "reference_date": ref}
    if key in _PRED_CACHE:
        return _PRED_CACHE[key]

    bundle = load_bundle()
    cb = bundle.get("crops", {}).get(crop)
    if cb is None:
        return pd.DataFrame(), {**info, "error": "no model for this crop"}

    known_end = min(end, ref + timedelta(days=16))
    to_date = STORE.get_weather_window(None, start, known_end) if status == "in_season" else pd.DataFrame()
    remain_start = (known_end + timedelta(days=1)) if status == "in_season" else start

    preds = []
    feats_list = []
    for k in range(1, ANALOG_YEARS + 1):
        analog = STORE.get_weather_window(
            None,
            date(remain_start.year - k, remain_start.month, min(remain_start.day, 28)),
            date(end.year - k, end.month, min(end.day, 28)),
            include_forecast=False,
        )
        if analog.empty and to_date.empty:
            continue
        analog = _shift_years(analog, k) if not analog.empty else analog
        season = pd.concat([to_date, analog], ignore_index=True)
        f = season_features(season, crop, hy)
        if f.empty:
            continue
        ratio = cb["model"].predict(f[FEATURE_COLUMNS])
        preds.append(pd.Series(ratio, index=f["district"]))
        feats_list.append(f.set_index("district")[FEATURE_COLUMNS])
    if not preds:
        return pd.DataFrame(), {**info, "error": "not enough weather data"}

    ratio_df = pd.concat(preds, axis=1)
    feats_mean = sum(feats_list) / len(feats_list)
    base = pd.Series(cb["baseline_5yr"])
    out = pd.DataFrame(
        {
            "district": ratio_df.index,
            "avg_5yr": base.reindex(ratio_df.index).to_numpy(),
        }
    )
    out["predicted"] = ratio_df.mean(axis=1).to_numpy() * out["avg_5yr"]
    out["low"] = ratio_df.min(axis=1).to_numpy() * out["avg_5yr"]
    out["high"] = ratio_df.max(axis=1).to_numpy() * out["avg_5yr"]
    out["change_pct"] = (out["predicted"] / out["avg_5yr"] - 1) * 100
    out["risk"] = pd.cut(out["change_pct"], bins=[-np.inf, -10, -4, np.inf], labels=["High", "Moderate", "Low"]).astype(str)
    out["division"] = out["district"].map(lambda d: DISTRICT_BY_NAME.get(d, {}).get("division", ""))
    out["lat"] = out["district"].map(lambda d: DISTRICT_BY_NAME.get(d, {}).get("lat"))
    out["lon"] = out["district"].map(lambda d: DISTRICT_BY_NAME.get(d, {}).get("lon"))

    # Drivers: standardised deviation of this season's features, weighted by importance
    imp = {r["feature"]: r["importance"] for r in cb["importance"]}
    drivers = []
    for district, row in feats_mean.iterrows():
        scores = []
        for fcol in FEATURE_COLUMNS:
            z = (row[fcol] - cb["feature_means"][fcol]) / (cb["feature_stds"][fcol] or 1)
            scores.append((abs(z) * (imp.get(fcol, 0) + 1e-4), fcol, z, row[fcol], cb["feature_means"][fcol]))
        top = sorted(scores, reverse=True)[:3]
        drivers.append(
            [{"feature": f, "z": round(float(z), 2), "value": round(float(v), 1), "normal": round(float(n), 1)} for _, f, z, v, n in top]
        )
    out["drivers"] = drivers
    out = out.round({"avg_5yr": 2, "predicted": 2, "low": 2, "high": 2, "change_pct": 1})
    out = out.sort_values("change_pct").reset_index(drop=True)
    info["metrics"] = cb["metrics"]
    info["importance"] = cb["importance"]
    _PRED_CACHE[key] = (out, info)
    return out, info


def model_info(crop: str) -> dict:
    cb = load_bundle().get("crops", {}).get(crop)
    if not cb:
        return {}
    return {"metrics": cb["metrics"], "importance": cb["importance"]}


def clear_cache() -> None:
    _PRED_CACHE.clear()


EXPLAIN_SYSTEM = """You explain a machine-learning model to Bangladeshi farmers and extension officers in plain language.
Write in {language}. Use ONLY the facts. Markdown: a bold one-line summary, then 3-5 bullets that explain
(1) what the model predicts, (2) which weather factors matter most and why agronomically (e.g. heat at flowering
causes empty grains), (3) why this district's prediction is above/below normal, (4) how accurate the model is
compared with simply using the 5-year average. Mention that yields are demo data if facts say so. No jargon."""


def explain_prediction(crop: str, district: str, lang: str = "en") -> dict:
    """LLM explanation of feature importances and the district's prediction (Task D2). Offline template fallback."""
    import json as _json

    from .data_store import STORE as _S
    from .llm_client import CLIENT, LLMError

    preds, info = predict_current(crop)
    row = preds[preds["district"] == district].iloc[0].to_dict() if not preds.empty and district in set(preds["district"]) else {}
    imp = [
        {"factor": FEATURE_LABELS.get(r["feature"], (r["feature"],))[0], "importance": round(r["importance"], 4)}
        for r in info.get("importance", [])[:6]
    ]
    facts = {
        "crop": crop, "district": district, "season_harvest_year": info.get("harvest_year"),
        "model": "Random forest on season weather features; target = yield / district's past average",
        "accuracy_holdout": info.get("metrics"), "feature_importance_top": imp,
        "prediction": {k: row.get(k) for k in ("predicted", "low", "high", "avg_5yr", "change_pct", "risk")},
        "drivers_this_season": [
            {"factor": FEATURE_LABELS.get(d["feature"], (d["feature"],))[0], "this_season": d["value"], "normal": d["normal"]}
            for d in row.get("drivers", [])
        ],
        "yields_are_demo_data": "yields" in _S.synthetic_parts(),
    }
    ok, reason = CLIENT.is_configured()
    if ok:
        try:
            res = CLIENT.chat([
                {"role": "system", "content": EXPLAIN_SYSTEM.format(language="Bangla (বাংলা script)" if lang == "bn" else "English")},
                {"role": "user", "content": "FACTS:\n" + _json.dumps(facts, ensure_ascii=False, default=str)},
            ], max_tokens=800)
            return {"markdown": res.text, "mode": "llm", "model": res.model, "facts": facts}
        except LLMError as exc:
            reason = str(exc)
    top = ", ".join(f"{i['factor']} ({i['importance']:.3f})" for i in imp[:3]) or "n/a"
    p = facts["prediction"]
    md = (f"**The model predicts {p.get('predicted')} t/ha for {district} ({p.get('change_pct')}% vs the 5-year average).**\n"
          f"- Most important weather factors: {top}\n"
          f"- Accuracy on held-out years: ±{(facts['accuracy_holdout'] or {}).get('mae_t_ha')} t/ha\n\n_{reason}_")
    return {"markdown": md, "mode": "offline", "model": None, "facts": facts}
