"""Fetch REAL weather from Open-Meteo, import your yield/price CSVs, and retrain the model.

Examples
--------
    python scripts/run_etl.py                      # first run: replaces demo weather with 5 years of real history
                                                   # later runs: only the last 92 days + 16-day forecast
    python scripts/run_etl.py --history-years 10   # rebuild with 10 years (pauses ~1 h for Open-Meteo's hourly limit)
    python scripts/run_etl.py --skip-weather       # only import data/raw/yields.csv and prices.csv
    python scripts/run_etl.py --no-train           # skip model retraining
"""

import argparse

import _bootstrap  # noqa: F401

from backend import etl, yield_model

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--history-years", type=int, default=None,
                    help="years of historical weather to (re)download (default: 5 on first run, 0 afterwards)")
    ap.add_argument("--past-days", type=int, default=92, help="recent observed days from the forecast API (max 92)")
    ap.add_argument("--skip-weather", action="store_true", help="do not call Open-Meteo")
    ap.add_argument("--no-train", action="store_true", help="do not retrain the yield model")
    args = ap.parse_args()

    if not args.skip_weather:
        etl.refresh_weather(history_years=args.history_years, past_days=args.past_days)
    etl.import_yields_csv()
    etl.import_prices_csv()

    if not args.no_train:
        print("\nRetraining yield-risk model ...")
        yield_model.train(verbose=True)
    print("\nDone. Restart the app (python app.py) to load the new data.")
