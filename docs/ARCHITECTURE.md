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

## Task A additions — `schema.py`, `query_engine.py`, `quality.py`

* `inspect_table()` extracts column name, dtype, unique count, null count, samples and ranges (in Arrow);
  `schema_for_prompt()` builds the compact JSON schema + data dictionary that the LLM receives.
* `aggregate()` supports direct group-by with several metrics (count, sum, mean, min, max) and filtered queries
  (categorical `pc.is_in` + numeric/date ranges). Every query is timed and logged (`QUERY_LOG`).
* `profile()` reports missing %, duplicate rows/keys, IQR outliers and column statistics; `clean_weather()` applies
  date parsing, name standardisation, duplicate removal and physical-range checks and returns a cleaning log.

## AI pipeline — `text_to_code.py`, `sandbox.py`, `insights.py`, `ai_pipeline.py`, `llm_client.py`

```
Ask the data:   question ─► Phase 1 LLM (schema JSON + synonyms + 5-turn memory) ─► pandas code
                         ─► Phase 2 sandbox (AST allowlist, restricted namespace, time/step limits)
                               └─ error ─► back to Phase 1 once (auto-correction)
                         ─► Phase 3 LLM ─► "CAPTION: …" + Markdown answer ─► auto chart (bar/line/scatter/table)
Insight presets: overview · trend & comparison · anomaly (z-score + IQR) ─► curated aggregations ─► LLM narrative
Farm advisor:   ReAct loop (thought → tool → observation, ≤ 5 steps, 9 tools incl. query_weather, visualize)
                ─► advisor LLM writes the answer; the trace is shown in a collapsible debug panel
```

`LLMClient` speaks the OpenAI-compatible `/chat/completions` API (OpenRouter, LM Studio, Ollama). It validates
responses: empty content, `finish_reason == "length"` (truncation), timeouts, HTTP 401/402/429/5xx, fallback models.

## UI — `app.py`

Navbar (district, crop, language, filters) · Offcanvas global filters → `store-filters` (session-persisted) ·
Tabs (one module each in `ui/`): Weather, Analytics, Crop map, Prices, Yield risk, Data quality, AI assistant.
Each tab renders only when active; dropdowns and radio buttons persist within the browser session.
Bootstrap and icons are bundled in `assets/`, so the UI works offline (`MAP_MODE=offline` for maps).
