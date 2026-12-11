"""In-memory query engine (Task A2, A4).

Two query modes, both running directly on the PyArrow tables held by the data store (no database server):

* Direct aggregation – group by one or more columns with several metrics per column
  (count, sum, mean, min, max), e.g. mean and max of tmax per division.
* Filtered query – categorical filters (`pc.is_in`) and numeric / date range filters are applied first,
  then the same aggregation runs on the filtered rows.

Every query returns a pandas DataFrame and is timed; the last queries are kept in `QUERY_LOG` and written
to the Python log so their execution time can be shown in the UI and the report.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from datetime import date

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from .data_store import STORE

log = logging.getLogger("query_engine")
QUERY_LOG: deque = deque(maxlen=50)
ALLOWED_AGGS = {"count", "sum", "mean", "min", "max"}


def _table(dataset: str) -> pa.Table:
    STORE.ensure_loaded()
    tables = {"weather": STORE.weather, "yields": STORE.yields, "prices": STORE.prices}
    if dataset not in tables:
        raise ValueError(f"Unknown dataset '{dataset}'. Use one of {list(tables)}")
    return tables[dataset]


def _scalar(value, typ: pa.DataType):
    if pa.types.is_date(typ) and isinstance(value, str):
        value = date.fromisoformat(value)
    return pa.scalar(value, typ)


def filter_table(
    table: pa.Table, filters: dict | None = None, ranges: dict | None = None, observed_only: bool = False
) -> pa.Table:
    """Categorical filters {col: value | [values]} and range filters {col: (low, high)}; None = open end."""
    mask = None

    def _and(m, cond):
        return cond if m is None else pc.and_(m, cond)

    if observed_only and "is_forecast" in table.column_names:
        mask = _and(mask, pc.invert(table["is_forecast"]))
    for col, val in (filters or {}).items():
        if val in (None, "", [], ()):
            continue
        values = val if isinstance(val, (list, tuple, set)) else [val]
        mask = _and(mask, pc.is_in(table[col], value_set=pa.array(list(values), type=table.schema.field(col).type)))
    for col, (lo, hi) in (ranges or {}).items():
        typ = table.schema.field(col).type
        if lo is not None:
            mask = _and(mask, pc.greater_equal(table[col], _scalar(lo, typ)))
        if hi is not None:
            mask = _and(mask, pc.less_equal(table[col], _scalar(hi, typ)))
    return table if mask is None else table.filter(mask)


def aggregate(
    dataset: str,
    group_by: list[str] | str | None,
    metrics: dict[str, list[str]],
    filters: dict | None = None,
    ranges: dict | None = None,
    observed_only: bool = True,
    sort_by: str | None = None,
    ascending: bool = False,
    limit: int | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Group-by aggregation with optional filters. Returns (result DataFrame, timing metadata).

    Example: aggregate("weather", ["division"], {"tmax": ["mean", "max"], "rain_mm": ["sum"]},
                       filters={"division": ["Rajshahi", "Khulna"]}, ranges={"date": ("2025-04-01", "2025-04-30")})
    """
    t0 = time.perf_counter()
    table = _table(dataset)
    groups = [group_by] if isinstance(group_by, str) else list(group_by or [])
    for col, aggs in metrics.items():
        bad = set(aggs) - ALLOWED_AGGS
        if bad:
            raise ValueError(f"Unsupported aggregation(s) {bad} for {col}; allowed: {sorted(ALLOWED_AGGS)}")
    filtered = filter_table(table, filters, ranges, observed_only=observed_only and dataset == "weather")
    spec = [(col, agg) for col, aggs in metrics.items() for agg in aggs]
    if groups:
        result = filtered.group_by(groups).aggregate(spec)
    else:
        arrays = [pc.count(filtered[c]) if a == "count" else getattr(pc, a)(filtered[c]) for c, a in spec]
        result = pa.table({f"{c}_{a}": [v.as_py()] for (c, a), v in zip(spec, arrays)})
    df = result.to_pandas()
    if sort_by and sort_by in df.columns:
        df = df.sort_values(sort_by, ascending=ascending)
    if limit:
        df = df.head(limit)
    df = df.reset_index(drop=True)
    ms = (time.perf_counter() - t0) * 1000
    meta = {
        "dataset": dataset,
        "mode": "filtered" if (filters or ranges) else "direct",
        "group_by": groups,
        "metrics": metrics,
        "rows_scanned": table.num_rows,
        "rows_matched": filtered.num_rows,
        "rows_returned": len(df),
        "ms": round(ms, 2),
    }
    QUERY_LOG.append(meta)
    log.info("query %s %s groups=%s rows=%d->%d %.1f ms", dataset, meta["mode"], groups, table.num_rows, filtered.num_rows, ms)
    return df, meta


def filtered_frame(
    dataset: str, filters: dict | None = None, ranges: dict | None = None, observed_only: bool = True, columns=None
) -> pd.DataFrame:
    """Rows of a dataset after Arrow filtering, as pandas (dates converted to datetime64 for pandas code)."""
    t = filter_table(_table(dataset), filters, ranges, observed_only=observed_only and dataset == "weather")
    if columns:
        t = t.select(columns)
    df = t.to_pandas()
    if "date" in df:
        df["date"] = pd.to_datetime(df["date"])
    return df
