"""Build step for Render (or any server). Called by render.yaml:

    pip install -r requirements.txt && python scripts/render_build.py

1. Uses the data you committed in data/processed/ (creates demo data only if it is missing).
2. Imports data/raw/yields.csv and prices.csv if you committed them.
3. If the committed weather is real, refreshes the last 92 days + 16-day forecast
   (small request; the multi-year history is downloaded on your PC, not here).
4. Trains the yield-risk model.

A failed weather refresh never fails the build — the committed data is used instead.
"""

import _bootstrap  # noqa: F401

from backend import etl, yield_model
from backend.config import SETTINGS
from backend.sample_data import generate_all

if __name__ == "__main__":
    have_data = all(p.exists() for p in (SETTINGS.weather_path, SETTINGS.yields_path, SETTINGS.prices_path))
    if not have_data:
        print("[build] No data in data/processed/ -> generating demo data")
        generate_all(verbose=True)

    etl.import_yields_csv()
    etl.import_prices_csv()

    if etl.weather_is_real():
        etl.FAST_FAIL = True  # never let a rate-limited server address stall the build
        try:
            etl.refresh_weather(allow_auto_history=False)
        except Exception as exc:  # network or rate limit: keep the committed data
            print(f"[build] Weather refresh skipped ({exc}); using committed data")
    else:
        print("[build] Weather is demo data. For real weather run `python scripts/run_etl.py` on your PC "
              "and commit data/processed/*.parquet")

    print("[build] Training yield-risk model ...")
    yield_model.train(verbose=True)
    print("[build] Done")
