# Architecture

![Architecture](architecture.png)

The design mirrors the loan-portfolio dashboard: a Parquet → PyArrow data layer filtered in Arrow, shared
`dcc.Store` filters, one callback per tab, and a phased AI assistant. Two things are different on purpose:

1. **A rule engine grounds the advice.** Agronomic thresholds (heavy rain ≥ 44 mm, heat at flowering, cold
   waves, late-blight weather …) are plain, testable Python. The LLM only rewrites the facts.
2. **Tool calling replaces `exec()`.** The router LLM picks named tools and arguments as JSON; Python validates
   them. Generated code is never executed, so there is no sandbox to escape and small models cope well.

## Data layer — `backend/data_store.py`

| Step | Code |
|---|---|
| Parquet files in `data/processed/` | `weather_daily.parquet`, `yields.parquet`, `prices.parquet` |
| Loaded once into PyArrow tables | `STORE.load()` (auto-generates demo data on first run) |
| Arrow filters | `get_forecast()`, `get_recent_weather()`, `get_season_slice()`, `get_yields()`, `get_prices()` |
| Generic filter | `DataStore.apply_filters(table, {col: values})` → `pc.is_in` |
| pandas | only the filtered slice is converted |

`reference_date` = the last *observed* weather day, so the demo works whatever today's date is.

## ETL — `backend/etl.py`, `scripts/run_etl.py`

* Open-Meteo forecast API: last 92 days + 16-day forecast, 16 districts per request.
* Open-Meteo archive (ERA5): history in 2-year chunks, 8 districts per request.
* Soil moisture is a simple daily bucket model from rain and ET0 (consistent for history and forecast).
* `data/raw/yields.csv` and `prices.csv` replace synthetic rows for the crops they contain.
* `AUTO_REFRESH`: when real weather is > 1 day old at start-up (a sleeping server waking up), the recent
  days + forecast are refreshed in a background thread; the data store swaps tables atomically.
* Optional nightly refresh inside the app (`ENABLE_SCHEDULER=true`, APScheduler).

## Deployment — `render.yaml`, `scripts/render_build.py`

Build: install packages → use the committed `data/processed/` → import CSVs → refresh forecast (if real
weather) → train the model. Start: `gunicorn app:server` (1 worker, 2 threads). Peak RAM ≈ 400 MB.

## Rule engine — `backend/rule_engine.py`

`evaluate(district, crop)` combines the crop stage (`crop_calendar.py`) with the 7-day forecast and returns
`Advisory` objects (severity, English + Bangla text, evidence). Rules: heavy rain, rain before spraying,
flood / haor flash flood, heat at flowering, cold for Boro seedlings, potato late blight, wheat blast, brown
planthopper, dry spell irrigation, harvest window, sowing window, off-season.

## Yield-risk model — `backend/yield_model.py`

* Features (`features.py`): season rain, rain days, heavy-rain days, mean max/min temperature, heat days,
  cold days, heat days at flowering, cool-humid days, ET0, water balance, soil moisture, longest dry spell.
* Target: yield ÷ district baseline (mean of previous years) → the model learns the weather effect.
* One `HistGradientBoostingRegressor` per crop; last 2 years held out for accuracy; permutation importance.
* Current season: observed + forecast days, the rest filled with each of the last 5 years ("analog years").
  Mean = prediction, min/max = range. Risk: ≤ −10 % High, ≤ −4 % Moderate.

## AI pipeline — `backend/ai_pipeline.py`, `tools.py`, `llm_client.py`

```
Preset button ──► fixed tool set ───────────────────────────┐
                                                             ▼
Question ──► Phase 1 router LLM (JSON plan) ──► Phase 2 tools ──► Phase 3 advisor LLM ──► Markdown
                  │  invalid JSON → retry once                      │ LLM down → rule-based template
                  └  LLM down → keyword router                     ▼
                                                     history (last 10) · PDF · Word
```

Tools: `get_weather_forecast`, `get_crop_advisories`, `get_crop_stage`, `get_yield_outlook`,
`get_price_trend`, `search_guidelines` (TF-IDF over `data/knowledge/*.md`), `rank_districts`.

`LLMClient` speaks the OpenAI-compatible `/chat/completions` API, so OpenRouter, LM Studio, Ollama or any
compatible server work by changing `.env`. It tries fallback models, retries 429/5xx, drops
`response_format` if a model rejects JSON mode, and strips `<think>` blocks.

## UI — `app.py`

Navbar (district, crop, language, filters, AI/data status) · Offcanvas filters → `store-filters` ·
Tabs: Weather, Crop map, Prices, Yield risk, AI advisor. Each tab renders only when active.
Bootstrap and icons are bundled in `assets/`, so the UI works offline (`MAP_MODE=offline` for maps).
