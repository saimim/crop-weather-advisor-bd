"""Task A4 benchmark: query latency on the full dataset and time/memory trade-offs of the storage format.

    python scripts/benchmark_queries.py

Writes docs/benchmark/query_benchmark.json and .md (used in the report).
"""

import json
import statistics
import tempfile
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd
import pyarrow.parquet as pq

from backend.config import PROJECT_ROOT, SETTINGS
from backend.data_store import STORE
from backend.query_engine import aggregate

OUT = PROJECT_ROOT / "docs" / "benchmark"


def timed(fn, repeats=7):
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    return {"best_ms": round(min(times), 2), "median_ms": round(statistics.median(times), 2), "max_ms": round(max(times), 2)}


if __name__ == "__main__":
    STORE.ensure_loaded()
    ref = STORE.reference_date
    rows = STORE.weather.num_rows
    queries = {
        "Direct: mean/max/min tmax + sum/count rain by division":
            lambda: aggregate("weather", ["division"], {"tmax": ["mean", "max", "min"], "rain_mm": ["sum", "count"]}),
        "Direct: sum rain by district (64 groups)":
            lambda: aggregate("weather", ["district"], {"rain_mm": ["sum", "mean"]}),
        "Filtered: 2 divisions, last 2 years, tmax >= 25, group by district":
            lambda: aggregate("weather", ["district"], {"rain_mm": ["sum", "mean"], "tmax": ["max"]},
                              filters={"division": ["Rajshahi", "Rangpur"]},
                              ranges={"date": (f"{ref.year - 1}-01-01", str(ref)), "tmax": (25, None)}),
        "Filtered: one district, one month, no grouping":
            lambda: aggregate("weather", None, {"tmax": ["mean", "max"], "rain_mm": ["sum"]},
                              filters={"district": ["Bogura"]}, ranges={"date": (f"{ref.year - 1}-04-01", f"{ref.year - 1}-04-30")}),
        "Filtered yields: Boro, latest year, group by division":
            lambda: aggregate("yields", ["division"], {"yield_t_ha": ["mean", "max"], "production_t": ["sum"]},
                              filters={"crop": ["boro"]}),
    }
    results = []
    for name, fn in queries.items():
        _, meta = fn()
        r = {"query": name, "rows_scanned": meta["rows_scanned"], "rows_matched": meta["rows_matched"], **timed(fn)}
        r["under_500ms"] = r["max_ms"] < 500
        results.append(r)
        print(f"{r['median_ms']:8.2f} ms  {name}")

    # storage trade-offs: Parquet vs CSV
    w_pd = STORE.weather.to_pandas()
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "weather.csv"
        t0 = time.perf_counter()
        w_pd.to_csv(csv_path, index=False)
        csv_write = time.perf_counter() - t0
        load_csv = timed(lambda: pd.read_csv(csv_path), repeats=3)
        csv_mb = csv_path.stat().st_size / 1e6
    load_parquet = timed(lambda: pq.read_table(SETTINGS.weather_path, use_threads=False), repeats=3)
    storage = {
        "rows": rows,
        "parquet_file_mb": round(SETTINGS.weather_path.stat().st_size / 1e6, 2),
        "csv_file_mb": round(csv_mb, 2),
        "parquet_load_ms": load_parquet["median_ms"],
        "csv_load_ms": load_csv["median_ms"],
        "csv_write_s": round(csv_write, 2),
        "arrow_in_memory_mb": round(STORE.weather.nbytes / 1e6, 2),
        "pandas_in_memory_mb": round(w_pd.memory_usage(deep=True).sum() / 1e6, 2),
    }
    print(json.dumps(storage, indent=2), encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "query_benchmark.json").write_text(json.dumps({"queries": results, "storage": storage}, indent=2), encoding="utf-8")
    lines = ["| Query | Rows scanned | Rows matched | Median ms | Max ms | < 500 ms |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['query']} | {r['rows_scanned']:,} | {r['rows_matched']:,} | {r['median_ms']} | {r['max_ms']} | "
              f"{'yes' if r['under_500ms'] else 'no'} |" for r in results]
    lines += ["", "| Storage | Parquet | CSV |", "|---|---|---|",
              f"| File size (MB) | {storage['parquet_file_mb']} | {storage['csv_file_mb']} |",
              f"| Load time (ms) | {storage['parquet_load_ms']} | {storage['csv_load_ms']} |",
              f"| In memory (MB) | Arrow {storage['arrow_in_memory_mb']} | pandas {storage['pandas_in_memory_mb']} |"]
    (OUT / "query_benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved {OUT / 'query_benchmark.md'}")
