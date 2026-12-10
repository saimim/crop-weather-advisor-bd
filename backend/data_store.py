"""In-memory data layer.

Parquet files are loaded once into PyArrow tables. All filtering happens in Arrow
(`pyarrow.compute`), and only the filtered slice is converted to pandas — the same
pattern as the portfolio dashboard (`_TABLE` -> Arrow filter -> pandas).
"""

from __future__ import annotations

import threading
from datetime import date, timedelta

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .config import SETTINGS
from .crop_calendar import current_or_next_season
from .districts import DISTRICT_BY_NAME

_LOCK = threading.RLock()

# Low-memory settings: the dataset is small, so multi-threaded reads and Arrow's own allocator only
# add RAM (≈30 MB). This matters on small servers such as Render's free plan (512 MB).
pa.set_memory_pool(pa.system_memory_pool())
pa.set_cpu_count(1)
pa.set_io_thread_count(1)


class DataStore:
    def __init__(self) -> None:
        self.weather: pa.Table | None = None
        self.yields: pa.Table | None = None
        self.prices: pa.Table | None = None
        self.reference_date: date = date.today()
        self.data_sources: dict[str, list[str]] = {}

    # ------------------------------------------------------------------ loading
    def ensure_loaded(self) -> "DataStore":
        if self.weather is None:
            self.load()
        return self

    def load(self) -> None:
        with _LOCK:
            missing = [p for p in (SETTINGS.weather_path, SETTINGS.yields_path, SETTINGS.prices_path) if not p.exists()]
            if missing:
                print("[data] Processed data not found -> generating sample data (first run) ...")
                from .sample_data import generate_all

                generate_all(verbose=True)

            # Read into locals first, then swap in one step, so a page that is rendering during a
            # background refresh never sees half-loaded data.
            weather = self._cast_date(pq.read_table(SETTINGS.weather_path, use_threads=False))
            yields = pq.read_table(SETTINGS.yields_path, use_threads=False)
            prices = self._cast_date(pq.read_table(SETTINGS.prices_path, use_threads=False))

            observed = pc.filter(weather, pc.invert(weather["is_forecast"]))
            reference_date = pc.max(observed["date"]).as_py() if observed.num_rows else date.today()
            # pc.unique avoids turning hundreds of thousands of strings into Python objects
            sources = {
                name: sorted(pc.unique(t["source"]).to_pylist())
                for name, t in (("weather", weather), ("yields", yields), ("prices", prices))
            }
            self.weather, self.yields, self.prices = weather, yields, prices
            self.reference_date, self.data_sources = reference_date, sources
            print(
                f"[data] Loaded weather={weather.num_rows:,} yields={yields.num_rows:,} "
                f"prices={prices.num_rows:,} | reference date {reference_date}"
            )

    def reload(self) -> None:
        self.load()

    @staticmethod
    def _cast_date(table: pa.Table) -> pa.Table:
        idx = table.schema.get_field_index("date")
        if idx >= 0 and not pa.types.is_date32(table.schema.field(idx).type):
            col = pc.cast(table["date"], pa.timestamp("s")) if pa.types.is_string(table.schema.field(idx).type) else table["date"]
            table = table.set_column(idx, "date", pc.cast(col, pa.date32()))
        return table

    # ------------------------------------------------------------------ filters
    @staticmethod
    def apply_filters(table: pa.Table, filters: dict | None) -> pa.Table:
        """Generic Arrow filter: {column: value or list of values}. Empty / None values are ignored."""
        if not filters:
            return table
        mask = None
        for col, val in filters.items():
            if val in (None, "", [], ()) or col not in table.column_names:
                continue
            values = val if isinstance(val, (list, tuple, set)) else [val]
            cond = pc.is_in(table[col], value_set=pa.array(list(values)))
            mask = cond if mask is None else pc.and_(mask, cond)
        return table if mask is None else table.filter(mask)

    @staticmethod
    def _date_range(table: pa.Table, start: date | None, end: date | None) -> pa.Table:
        if start is not None:
            table = table.filter(pc.greater_equal(table["date"], pa.scalar(start, pa.date32())))
        if end is not None:
            table = table.filter(pc.less_equal(table["date"], pa.scalar(end, pa.date32())))
        return table

    # ------------------------------------------------------------------ weather
    def get_forecast(self, districts: list[str] | str | None = None, days: int = 16) -> pd.DataFrame:
        """Forecast rows (is_forecast = True) for the next `days` days."""
        self.ensure_loaded()
        t = self.weather.filter(self.weather["is_forecast"])
        t = self.apply_filters(t, {"district": districts})
        t = self._date_range(t, self.reference_date + timedelta(days=1), self.reference_date + timedelta(days=days))
        return t.to_pandas().sort_values(["district", "date"]).reset_index(drop=True)

    def get_recent_weather(self, districts: list[str] | str | None = None, days: int = 30) -> pd.DataFrame:
        """Observed weather for the last `days` days up to the reference date."""
        self.ensure_loaded()
        t = self.weather.filter(pc.invert(self.weather["is_forecast"]))
        t = self.apply_filters(t, {"district": districts})
        t = self._date_range(t, self.reference_date - timedelta(days=days - 1), self.reference_date)
        return t.to_pandas().sort_values(["district", "date"]).reset_index(drop=True)

    def get_weather_window(
        self, districts: list[str] | str | None, start: date, end: date, include_forecast: bool = True
    ) -> pd.DataFrame:
        self.ensure_loaded()
        t = self.weather if include_forecast else self.weather.filter(pc.invert(self.weather["is_forecast"]))
        t = self.apply_filters(t, {"district": districts})
        t = self._date_range(t, start, end)
        return t.to_pandas().sort_values(["district", "date"]).reset_index(drop=True)

    def get_season_slice(self, crop: str, districts: list[str] | str | None = None) -> tuple[pd.DataFrame, dict]:
        """Weather for the crop season relevant today (in-season to date + forecast, or the upcoming season)."""
        self.ensure_loaded()
        hy, start, end, status = current_or_next_season(crop, self.reference_date)
        if status == "upcoming":
            df = pd.DataFrame()
        else:
            df = self.get_weather_window(districts, start, min(end, self.reference_date + timedelta(days=16)))
        return df, {"harvest_year": hy, "start": start, "end": end, "status": status}

    def get_all_weather(self, observed_only: bool = True) -> pd.DataFrame:
        self.ensure_loaded()
        t = self.weather.filter(pc.invert(self.weather["is_forecast"])) if observed_only else self.weather
        return t.to_pandas()

    def climatology(self, district: str, start: date, end: date) -> dict:
        """Long-term average for the same calendar window (used to compare forecast vs normal)."""
        self.ensure_loaded()
        t = self.weather.filter(pc.invert(self.weather["is_forecast"]))
        t = self.apply_filters(t, {"district": district})
        df = t.select(["date", "tmax", "tmin", "rain_mm"]).to_pandas()
        if df.empty:
            return {}
        d = pd.to_datetime(df["date"])
        doy = d.dt.dayofyear
        s, e = pd.Timestamp(start).dayofyear, pd.Timestamp(end).dayofyear
        mask = doy.between(s, e) if s <= e else (doy >= s) | (doy <= e)
        sub = df[mask & (d < pd.Timestamp(self.reference_date - timedelta(days=30)))]
        n_years = max(sub["date"].map(lambda x: x.year).nunique(), 1)
        return {
            "rain_total_normal": round(float(sub["rain_mm"].sum()) / n_years, 1),
            "tmax_mean_normal": round(float(sub["tmax"].mean()), 1),
            "tmin_mean_normal": round(float(sub["tmin"].mean()), 1),
            "years": n_years,
        }

    # ------------------------------------------------------------------ yields
    def get_yields(
        self,
        crops: list[str] | str | None = None,
        districts: list[str] | str | None = None,
        divisions: list[str] | str | None = None,
        year_range: tuple[int, int] | None = None,
    ) -> pd.DataFrame:
        self.ensure_loaded()
        t = self.apply_filters(self.yields, {"crop": crops, "district": districts, "division": divisions})
        if year_range:
            t = t.filter(pc.and_(pc.greater_equal(t["year"], year_range[0]), pc.less_equal(t["year"], year_range[1])))
        return t.to_pandas()

    def yield_years(self) -> tuple[int, int]:
        self.ensure_loaded()
        years = self.yields["year"]
        return int(pc.min(years).as_py()), int(pc.max(years).as_py())

    # ------------------------------------------------------------------ prices
    def get_prices(
        self, commodity: str | list[str] | None, markets: list[str] | str | None = None, days: int | None = 365
    ) -> pd.DataFrame:
        self.ensure_loaded()
        t = self.apply_filters(self.prices, {"commodity": commodity, "market": markets})
        if days:
            t = self._date_range(t, self.reference_date - timedelta(days=days), None)
        return t.to_pandas().sort_values(["market", "date"]).reset_index(drop=True)

    def price_markets(self) -> list[str]:
        self.ensure_loaded()
        markets = sorted(pc.unique(self.prices["market"]).to_pylist())
        if "National average" in markets:
            markets.remove("National average")
            markets.insert(0, "National average")
        return markets

    # ------------------------------------------------------------------ misc
    def is_synthetic(self) -> bool:
        self.ensure_loaded()
        return any("synthetic" in v for v in self.data_sources.values())

    def synthetic_parts(self) -> list[str]:
        """Which datasets still contain demo rows: subset of ['weather', 'yields', 'prices']."""
        self.ensure_loaded()
        return [k for k, v in self.data_sources.items() if "synthetic" in v]

    @staticmethod
    def district_meta(name: str) -> dict:
        return DISTRICT_BY_NAME.get(name, {})


STORE = DataStore()
