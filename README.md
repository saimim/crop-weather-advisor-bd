# Crop & Weather Advisor · কৃষি ও আবহাওয়া পরামর্শক

An AI-powered analytics and advisory platform for Bangladesh agriculture. It combines real daily weather for all
64 districts (Open-Meteo), crop calendars, a yield-risk model and market prices with a bilingual (Bangla / English)
AI assistant that turns plain-language questions into pandas code, runs it in a sandbox, and explains the result.

![Architecture](docs/architecture.png)

| Tab | What it shows |
|---|---|
| Weather | 16-day forecast per district, KPIs vs normal, crop-stage strip, rule-based advisories |
| Analytics | heatmap / correlation matrix, box & violin plots, animated monthly map, 3D seasonal surface, sunburst, drill-down stacked bar, regression with 95% CI |
| Crop map | district yield / production / area map, top districts, yield history |
| Prices | price trends by market, 7/30/365-day change, seasonal pattern |
| Yield risk | random-forest prediction vs 5-year average, risk map, drivers, "Explain the model with AI" |
| Data quality | schema inspection (JSON given to the LLM), profiling card (missing %, duplicates, IQR outliers), cleaning log, live query benchmark |
| AI assistant | **Ask the data** (text-to-code, auto chart + caption, insight presets) and **Farm advisor** (ReAct agent with tools and a reasoning-chain panel); 5-turn memory, reset, PDF/Word export |

A global filter panel (divisions, year range, markets, forecast horizon) applies to every tab and to the AI.
Every chart has a title, axis labels, tooltips and a PNG download button.

## 1. Setup (Windows)

```powershell
cd crop-weather-advisor
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env        # then edit .env (see step 2)
python app.py
```

Open http://127.0.0.1:8050. The **first start takes about a minute**: it creates demo data and trains the
yield model. Later starts take a few seconds.

macOS / Linux: use `source .venv/bin/activate` and `cp .env.example .env`.

## 2. Connect the AI (OpenRouter — no local RAM needed)

1. Create a free account at https://openrouter.ai and make a key at https://openrouter.ai/keys
2. In `.env` set:
   ```
   LLM_PROVIDER=openrouter
   OPENROUTER_API_KEY=sk-or-...
   OPENROUTER_MODEL=openrouter/free
   ```
   `openrouter/free` automatically routes to a currently available free model. To pin a model, put any
   model id from https://openrouter.ai/models (free ones end in `:free`). Add backups in
   `OPENROUTER_FALLBACK_MODELS` (comma-separated). Keep only `:free` models there if you never want charges.
3. Test it: `python scripts/test_llm.py` (or `python scripts/test_llm.py "বগুড়ায় এই সপ্তাহে বৃষ্টি হবে?"`)

Free models have rate limits and can be slow or busy; the app then falls back to rule-based answers
automatically and tells you so under the answer.

**Other providers** — change only `.env`:

| Provider | Settings |
|---|---|
| LM Studio | `LLM_PROVIDER=lmstudio`, `LMSTUDIO_MODEL=<model id shown in LM Studio>` |
| Ollama | `LLM_PROVIDER=ollama`, `OLLAMA_MODEL=qwen2.5:3b` |
| Any OpenAI-compatible API | `LLM_PROVIDER=openai_compatible`, `CUSTOM_BASE_URL`, `CUSTOM_API_KEY`, `CUSTOM_MODEL` |
| No AI | `LLM_PROVIDER=none` (rule-based answers only) |

## 3. Use real data

```powershell
python scripts/run_etl.py                     # real Open-Meteo weather: 5 years history + forecast (~10 min)
python scripts/run_etl.py --history-years 10  # better yield model; pauses ~1 hour for Open-Meteo's free limit
```

The download is paced automatically to stay inside Open-Meteo's free limits (600 calls/min, 5,000/hour,
10,000/day — long histories count as many calls). Later runs only fetch the last 92 days + forecast.

Then add BBS yields and DAM prices as CSV files — see [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md) and
`data/raw/README.md`. The banner shows which parts are still demo data.

## 4. Put it online (GitHub + Render, free)

GitHub stores the code; [Render](https://render.com) runs it and gives you a public link. Everything Render
needs is already in the project: `render.yaml`, `scripts/render_build.py`, `gunicorn`, `.python-version`.

**Step 1 — download real weather on your PC** (the server must not do this: Open-Meteo limits shared servers sooner)
```powershell
python scripts/run_etl.py
python app.py                 # check it looks right, then Ctrl+C
```

**Step 2 — push to GitHub** (create an empty repo `crop-weather-advisor` at https://github.com/new first)
```powershell
git init
git add .
git status                    # .env and .venv must NOT be listed
git commit -m "Crop & Weather Advisor"
git branch -M main
git remote add origin https://github.com/<your-username>/crop-weather-advisor.git
git push -u origin main
```
The weather data in `data/processed/` is committed on purpose; your `.env` (API key) is not.

**Step 3 — deploy on Render**
1. Sign up at https://render.com with your GitHub account.
2. **New → Blueprint** → choose the `crop-weather-advisor` repository.
3. Paste your OpenRouter key when it asks for `OPENROUTER_API_KEY` → **Apply**.
4. Wait for the build (~5 min). Your app is at `https://crop-weather-advisor.onrender.com` (or similar).

After that, every `git push` redeploys. To update the weather history, run `python scripts/run_etl.py`
on your PC and push again. The server itself refreshes the 16-day forecast whenever it wakes up.

Free-plan notes: the app sleeps after 15 minutes without visitors and needs about a minute to wake up;
512 MB RAM / 0.1 CPU make it slower than on your PC (the Yield risk tab can take 20–60 s the first time).
The app uses about 420 MB at most. If Render reports "out of memory", change `--threads 2` to `--threads 1`
in `render.yaml`, or choose a paid instance.

## 5. Project structure

```
crop-weather-advisor/
├── app.py                    # Dash app: layout, navbar, global filters (tabs live in ui/)
├── ui/                       # one module per tab: weather, analytics, crops, data, ai
├── backend/
│   ├── config.py             # settings from .env
│   ├── districts.py          # 64 districts (EN/BN, coordinates), crops, name matching
│   ├── crop_calendar.py      # growth stages & seasons per crop
│   ├── data_store.py         # Parquet → PyArrow → filters → pandas
│   ├── sample_data.py        # synthetic demo data generator
│   ├── etl.py                # Open-Meteo fetch (rate-limited), CSV imports, refresh job
│   ├── features.py           # season weather features
│   ├── rule_engine.py        # deterministic advisories (EN/BN)
│   ├── yield_model.py        # random-forest yield-risk model + LLM explanation
│   ├── knowledge.py          # TF-IDF search over data/knowledge
│   ├── tools.py              # Phase 2 tools the AI may call
│   ├── llm_client.py         # OpenRouter / LM Studio / Ollama client
│   ├── ai_pipeline.py        # ReAct farm-advisor agent (+ offline keyword router)
│   ├── text_to_code.py       # 3-phase NL → pandas → answer pipeline
│   ├── sandbox.py            # AST-checked, restricted execution of generated code
│   ├── insights.py           # overview / trend / anomaly presets
│   ├── schema.py             # schema inspection + data dictionary + synonyms
│   ├── query_engine.py       # Arrow group-by + filtered queries, timed
│   ├── quality.py            # profiling + cleaning steps
│   ├── charts_analytics.py   # analytics charts, 3D surface, AI auto-chart
│   ├── charts.py             # Plotly figures
│   └── exporters.py          # PDF (Bangla shaping) and Word export
├── assets/                   # CSS, bundled Bootstrap + icons (works offline)
├── data/
│   ├── raw/                  # your CSVs (yields.csv, prices.csv) + templates
│   ├── processed/            # Parquet store (generated)
│   ├── models/               # trained model (generated)
│   ├── knowledge/            # guidance notes for the AI
│   ├── geo/                  # optional district GeoJSON
│   └── fonts/                # Noto Sans Bengali (merged with Latin) for PDFs
├── docs/                     # architecture, data sources, diagram, benchmark results
├── tests/                    # pytest unit tests
├── scripts/                  # run_etl, render_build, benchmark_queries, benchmark_llm, train_yield_model, test_llm, …
├── render.yaml               # Render Blueprint (free web service)
├── .python-version           # Python version for Render
├── .env.example / .env
└── requirements.txt
```

## 6. Settings worth knowing (`.env`)

| Key | Default | Meaning |
|---|---|---|
| `DEFAULT_LANGUAGE` | `bn` | UI/answer language at start (`bn` or `en`) |
| `DEFAULT_DISTRICT`, `DEFAULT_CROP` | `Bogura`, `boro` | initial selection |
| `MAP_MODE` | `tiles` | `offline` draws maps without internet |
| `AUTO_REFRESH` | `true` | refresh recent weather + forecast at start-up when real data is a day old |
| `ENABLE_SCHEDULER` | `false` | refresh weather nightly while the app runs |
| `LLM_TIMEOUT` | `90` | seconds per LLM call |

## 7. Troubleshooting

* **Maps are empty** — no internet for map tiles: set `MAP_MODE=offline`.
* **"OPENROUTER_API_KEY is empty"** — add the key to `.env` and restart.
* **402 from OpenRouter** — the model is not free; use `openrouter/free` or a `:free` model.
* **429 / slow answers** — free-model rate limit; wait a minute or add fallback models.
* **Bangla looks broken in the PDF** — make sure `uharfbuzz` installed (`pip install uharfbuzz`).
* **`run_etl.py` says "rate limited"** — it waits and retries automatically; just leave it running.
* **Render build fails** — open the build log; most often a typo in the API key or a package install error.
* **Start fresh** — delete `data/processed/*.parquet` and `data/models/*` and restart.

## 8. Benchmarks and tests

```powershell
python scripts/benchmark_queries.py   # query latency (< 500 ms) and Parquet vs CSV trade-offs -> docs/benchmark/
python scripts/benchmark_llm.py       # 12 questions through the live LLM pipeline, scored against pandas ground truth
python -m pytest -q                   # sandbox security, cleaning steps, profiling, chart selection
```

## Security note: the code sandbox

LLM-generated pandas code runs in `backend/sandbox.py`: an AST allowlist rejects imports, private/dunder
attributes, `eval`/`exec`/`open`/`getattr`, file and network I/O methods (`read_*`, `to_csv`, …); the code
sees only `pd`, `np` and the three filtered DataFrames with a small set of safe built-ins; a trace function stops
it after 8 s or 200,000 steps. See the module docstring for the full rationale.

## Disclaimer

The advice is general guidance generated from weather forecasts, statistics and simple rules. Farmers should
confirm decisions — especially pesticide use — with their Upazila Agriculture Officer or Krishi Call Centre 16123.

Fonts: Noto Sans / Noto Sans Bengali (SIL OFL 1.1). Bootstrap and Bootstrap Icons (MIT).
