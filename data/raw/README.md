# Raw data you can add

Put real data here and run `python scripts/run_etl.py --skip-weather` (or the full `run_etl.py`).
Real data **replaces the synthetic rows for the same crops/commodities**; everything else stays.

## yields.csv  (BBS Yearbook of Agricultural Statistics)

| column | example | notes |
|---|---|---|
| district | Bogura | any spelling: Bogra, বগুড়া … are matched automatically |
| crop | boro | boro, aman, aus, wheat, potato, jute, maize, mustard (Bangla names work too) |
| year | 2024 | the **harvest year** of the season (Boro 2023-24 → 2024) |
| area_ha | 185000 | hectares (BBS often reports acres: ha = acres ÷ 2.47105) |
| production_t | 780000 | metric tons (clean rice for rice crops) |
| yield_t_ha | 4.2 | optional — computed from production ÷ area if missing |

See `yields_template.csv`.

## prices.csv  (DAM / TCB market prices)

| column | example | notes |
|---|---|---|
| commodity | rice | rice, wheat, potato, jute, maize, mustard |
| market | National average | or a division name: Dhaka, Rajshahi, … |
| date | 2026-11-30 | YYYY-MM-DD |
| price_tk_kg | 58.5 | taka per kg |

See `prices_template.csv`.
