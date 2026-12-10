# Data sources

The project ships with **synthetic demo data** so it runs immediately. Replace it step by step.

## 1. Weather — Open-Meteo (free, no API key)

```bash
python scripts/run_etl.py                    # first run: 5 years of history + 16-day forecast (~10 min)
python scripts/run_etl.py --history-years 10 # better model; pauses ~1 h for the hourly limit
```

Free-API limits: 600 calls/minute, 5,000/hour, 10,000/day. Open-Meteo counts long requests as several
calls (locations × days/14 × variables/10), so 5 years for 64 districts ≈ 4,200 calls and 10 years ≈ 8,400.
`etl.py` paces requests to stay inside these limits. Later runs fetch only the last 92 days + forecast (≈250).
Run the history download on your own PC — shared servers (Render, Vercel …) hit the limits sooner.

* Forecast API: `https://api.open-meteo.com/v1/forecast` (recent 92 days + 16-day forecast)
* Historical archive (ERA5): `https://archive-api.open-meteo.com/v1/archive`
* Variables: daily max/min temperature, precipitation, FAO ET0, mean relative humidity.
* Free for non-commercial use; check Open-Meteo's terms and rate limits for commercial deployment.

Run it daily (Windows Task Scheduler) or set `ENABLE_SCHEDULER=true` in `.env` to refresh while the app runs.

## 2. Crop yields — Bangladesh Bureau of Statistics (BBS)

* **Yearbook of Agricultural Statistics** (bbs.gov.bd) — district area and production for major crops.
* The 2003–2016 district series is also available in machine-readable form via FEWS NET's Data Explorer.
* The Ministry of Agriculture's crop situation reports give current national figures.

Convert the tables to `data/raw/yields.csv` (see `data/raw/README.md`), then:

```bash
python scripts/run_etl.py --skip-weather
```

Note: BBS reports Aus/Aman/Boro by crop year and often in acres and maunds — convert to hectares and
metric tons. The model needs at least 4 seasons and ~60 district-years per crop.

## 3. Market prices — DAM / TCB

* Department of Agricultural Marketing (dam.gov.bd) publishes daily wholesale/retail prices.
* TCB publishes daily Dhaka retail prices.

Save as `data/raw/prices.csv` (commodity, market, date, price_tk_kg).

## 4. District boundaries (optional)

See `data/geo/README.md`. Without a file the map shows district headquarters as dots.

## 5. Guidance notes for the AI

`data/knowledge/*.md` are short general notes written for this project. Add official DAE / BRRI / BARI /
BMD material you have permission to use — each `## heading` becomes a searchable chunk.

## Official channels to point farmers to

* Bangladesh Meteorological Department (BMD) — weather and agro-met bulletins
* Flood Forecasting and Warning Centre (FFWC) — flood forecasts
* Krishi Call Centre — 16123
* Upazila Agriculture Officer (DAE)
