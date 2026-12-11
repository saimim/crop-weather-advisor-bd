"""Schema inspection (Task A1) and the data dictionary given to the LLM.

`inspect_table()` extracts, for every column: name, data type, unique count, null count, sample values and
(for numbers) min / max / mean. `schema_for_prompt()` turns the three datasets into compact JSON that the
text-to-code prompt injects, together with column descriptions, business context and synonyms.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

# --------------------------------------------------------------------------- data dictionary
DESCRIPTIONS: dict[str, dict] = {
    "weather": {
        "title": "Daily district weather (Open-Meteo)",
        "grain": "one row per district per day; rows with is_forecast=True are the 16-day forecast",
        "columns": {
            "district": "District name (64 districts of Bangladesh, English spelling e.g. Bogura, Chattogram)",
            "division": "Administrative division (8): Dhaka, Chattogram, Rajshahi, Khulna, Barishal, Sylhet, Rangpur, Mymensingh",
            "date": "Calendar date (datetime64)",
            "tmax": "Daily maximum air temperature at 2 m, °C",
            "tmin": "Daily minimum air temperature at 2 m, °C",
            "rain_mm": "Daily total precipitation, mm",
            "rh_mean": "Daily mean relative humidity, %",
            "et0_mm": "FAO reference evapotranspiration (crop water demand), mm/day",
            "soil_moisture": "Estimated topsoil moisture index from a rain/ET0 bucket model, m³/m³ (0.12–0.48)",
            "is_forecast": "True for forecast days after the last observed day",
            "source": "Data source tag (open-meteo / open-meteo-archive)",
        },
    },
    "yields": {
        "title": "Seasonal crop yield by district (demo data until BBS CSVs are imported)",
        "grain": "one row per district, crop and harvest year",
        "columns": {
            "district": "District name",
            "division": "Administrative division",
            "crop": "Crop key: boro, aman, aus (rice seasons), wheat, potato, jute, maize, mustard",
            "year": "Harvest year of the season (int)",
            "area_ha": "Cultivated area, hectares",
            "yield_t_ha": "Yield, tonnes per hectare",
            "production_t": "Production, tonnes",
            "source": "synthetic (demo) or bbs-csv (official)",
        },
    },
    "prices": {
        "title": "Daily market prices (demo data until DAM CSVs are imported)",
        "grain": "one row per commodity, market and day",
        "columns": {
            "commodity": "rice, wheat, potato, jute, maize, mustard",
            "market": "'National average' or a division name",
            "date": "Calendar date (datetime64)",
            "price_tk_kg": "Price in Bangladeshi taka per kg",
            "source": "synthetic (demo) or dam-csv (official)",
        },
    },
}

# Informal words -> columns / values (English + Bangla). Shown to the LLM and used by the offline resolver.
SYNONYMS: dict[str, str] = {
    "rainfall": "weather.rain_mm", "rain": "weather.rain_mm", "precipitation": "weather.rain_mm",
    "বৃষ্টি": "weather.rain_mm", "বৃষ্টিপাত": "weather.rain_mm", "wet": "weather.rain_mm",
    "temperature": "weather.tmax (use tmin for nights/cold)", "heat": "weather.tmax", "hot": "weather.tmax",
    "hottest": "weather.tmax", "গরম": "weather.tmax", "তাপমাত্রা": "weather.tmax / weather.tmin",
    "cold": "weather.tmin", "coldest": "weather.tmin", "night": "weather.tmin", "শীত": "weather.tmin",
    "humidity": "weather.rh_mean", "humid": "weather.rh_mean", "আর্দ্রতা": "weather.rh_mean",
    "evaporation": "weather.et0_mm", "evapotranspiration": "weather.et0_mm", "water demand": "weather.et0_mm",
    "soil moisture": "weather.soil_moisture", "soil water": "weather.soil_moisture", "মাটির আর্দ্রতা": "weather.soil_moisture",
    "zila": "district", "zilla": "district", "জেলা": "district", "city": "district", "place": "district",
    "region": "division", "বিভাগ": "division", "area": "division (or yields.area_ha for cultivated area)",
    "yield": "yields.yield_t_ha", "productivity": "yields.yield_t_ha", "ফলন": "yields.yield_t_ha",
    "production": "yields.production_t", "output": "yields.production_t", "উৎপাদন": "yields.production_t",
    "harvest": "yields.production_t", "acreage": "yields.area_ha",
    "price": "prices.price_tk_kg", "cost": "prices.price_tk_kg", "rate": "prices.price_tk_kg", "দাম": "prices.price_tk_kg",
    "rice": "yields.crop in (boro, aman, aus) / prices.commodity='rice'", "ধান": "rice", "paddy": "rice",
    "বোরো": "boro", "আমন": "aman", "আউশ": "aus", "গম": "wheat", "আলু": "potato", "পাট": "jute",
    "ভুট্টা": "maize", "সরিষা": "mustard", "corn": "maize",
}

BUSINESS_CONTEXT = (
    "Bangladesh crop & weather advisory platform for farmers and extension officers. Weather is real "
    "(Open-Meteo, 64 district headquarters). Crop seasons: Boro (Nov–May, irrigated rice), Aus (Mar–Aug), "
    "Aman (Jun–Dec, monsoon rice), wheat/potato/maize/mustard in Rabi (Nov–Apr), jute (Mar–Sep). "
    "Heavy rain = ≥44 mm/day (BMD). Heat stress for rice at flowering ≥35 °C, wheat ≥30 °C. Cold wave ≤10 °C."
)


@dataclass
class ColumnInfo:
    name: str
    dtype: str
    unique: int
    nulls: int
    null_pct: float
    samples: list
    description: str = ""
    min: float | str | None = None
    max: float | str | None = None
    mean: float | None = None


@dataclass
class TableSchema:
    name: str
    title: str
    rows: int
    grain: str
    columns: list[ColumnInfo] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _py(v):
    if v is None:
        return None
    if hasattr(v, "isoformat"):
        return v.isoformat()
    if isinstance(v, float):
        return round(v, 3)
    return v


def inspect_table(name: str, table: pa.Table, n_samples: int = 4) -> TableSchema:
    """Column-level schema for an Arrow table (computed in Arrow, so it is fast for large tables)."""
    desc = DESCRIPTIONS.get(name, {})
    out = TableSchema(name, desc.get("title", name), table.num_rows, desc.get("grain", ""))
    for col_name in table.column_names:
        col = table[col_name]
        nulls = col.null_count
        uniq = pc.unique(col)
        samples = [_py(v) for v in uniq.slice(0, n_samples).to_pylist()]
        info = ColumnInfo(
            name=col_name,
            dtype=str(col.type),
            unique=len(uniq),
            nulls=nulls,
            null_pct=round(100 * nulls / max(table.num_rows, 1), 2),
            samples=samples,
            description=desc.get("columns", {}).get(col_name, ""),
        )
        if pa.types.is_integer(col.type) or pa.types.is_floating(col.type):
            mm = pc.min_max(col).as_py()
            info.min, info.max = _py(mm["min"]), _py(mm["max"])
            info.mean = _py(pc.mean(col).as_py())
        elif pa.types.is_date(col.type) or pa.types.is_timestamp(col.type):
            mm = pc.min_max(col).as_py()
            info.min, info.max = _py(mm["min"]), _py(mm["max"])
        out.columns.append(info)
    return out


def inspect_all(store) -> dict[str, TableSchema]:
    store.ensure_loaded()
    return {
        "weather": inspect_table("weather", store.weather),
        "yields": inspect_table("yields", store.yields),
        "prices": inspect_table("prices", store.prices),
    }


def schema_for_prompt(store) -> str:
    """Compact JSON schema for the LLM: description, dtype, samples and ranges per column."""
    schemas = inspect_all(store)
    compact = {}
    for name, sch in schemas.items():
        cols = {}
        for c in sch.columns:
            if c.name == "source":
                continue
            entry = {"type": "datetime64" if c.name == "date" else c.dtype, "desc": c.description}
            if c.min is not None:
                entry["range"] = [c.min, c.max]
            if c.name != "date" and c.min is None:
                if c.unique <= 12:  # small categorical: list every value
                    entry["values"] = sorted(pc.unique(store_table(store, name)[c.name]).to_pylist(), key=str)
                else:
                    entry["examples"] = c.samples[:3]
            cols[c.name] = entry
        compact[name] = {"rows": sch.rows, "grain": sch.grain, "columns": cols}
    return json.dumps(compact, ensure_ascii=False, default=str)


def store_table(store, name: str) -> pa.Table:
    return {"weather": store.weather, "yields": store.yields, "prices": store.prices}[name]


def schema_frame(schema: TableSchema) -> pd.DataFrame:
    """Schema as a table for the UI."""
    return pd.DataFrame(
        [
            {
                "Column": c.name,
                "Type": c.dtype,
                "Unique": c.unique,
                "Nulls": c.nulls,
                "Min": c.min,
                "Max": c.max,
                "Samples": ", ".join(str(s) for s in c.samples[:3]),
                "Description": c.description,
            }
            for c in schema.columns
        ]
    )


def resolve_terms(question: str) -> dict[str, str]:
    """Which synonyms appear in a question (used for debugging, tests and the offline router)."""
    q = question.lower()
    return {term: target for term, target in SYNONYMS.items() if term in q}
