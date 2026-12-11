"""Unit tests for the safety-critical and data-quality parts. Run: python -m pytest -q"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import sandbox  # noqa: E402
from backend.charts_analytics import auto_chart_type  # noqa: E402
from backend.quality import clean_weather, iqr_outliers, profile  # noqa: E402

FRAMES = {"weather": pd.DataFrame({"district": ["A", "B", "A"], "rain_mm": [1.0, 5.0, 3.0]}),
          "yields": pd.DataFrame(), "prices": pd.DataFrame()}


def test_sandbox_runs_valid_code():
    df, info = sandbox.run("result = weather.groupby('district', as_index=False)['rain_mm'].sum()", FRAMES)
    assert list(df["rain_mm"]) == [4.0, 5.0] and info["exec_ms"] >= 0


@pytest.mark.parametrize("code", [
    "import os\nresult = 1",
    "result = ().__class__.__bases__[0].__subclasses__()",
    "result = __import__('os')",
    "result = open('/etc/passwd').read()",
    "result = pd.read_csv('http://example.com/x.csv')",
    "weather.to_csv('x.csv')\nresult = 1",
    "result = getattr(pd, 'read_csv')",
    "result = weather.query('@pd')",
    "result = weather.eval('rain_mm * 2')",
    "x = 1",
])
def test_sandbox_blocks_unsafe_code(code):
    with pytest.raises(sandbox.SandboxError):
        sandbox.run(code, FRAMES, time_limit=2)


def test_sandbox_stops_infinite_loop():
    with pytest.raises(sandbox.SandboxError, match="too many steps|time limit"):
        sandbox.run("x = 0\nwhile True:\n    x += 1\nresult = x", FRAMES, time_limit=2)


def test_cleaning_steps_fix_injected_errors():
    raw = pd.DataFrame({
        "district": ["Bogra", "Dhaka", "Dhaka", "Nowhere"],
        "division": ["", "", "", ""],
        "date": ["2025-01-01", "2025-01-01", "2025-01-01", "2025-01-01"],
        "tmax": [25.0, 18.0, 18.0, 20.0], "tmin": [12.0, 26.0, 26.0, 10.0],
        "rain_mm": [-2.0, 0.0, 0.0, 1.0], "rh_mean": [120.0, 80.0, 80.0, 50.0],
        "et0_mm": [2.0, 2.0, 2.0, 2.0], "soil_moisture": [0.3, 0.3, 0.3, 0.3],
    })
    clean, log = clean_weather(raw)
    assert log["district_names_standardised"] == 1 and "Bogura" in set(clean["district"])
    assert log["unknown_districts_dropped"] == 1
    assert log["duplicate_rows_removed"] == 1
    assert log["negative_rain_fixed"] == 1 and (clean["rain_mm"] >= 0).all()
    assert log["humidity_clipped"] == 1 and clean["rh_mean"].max() <= 100
    assert log["tmax_tmin_swapped"] == 1 and (clean["tmax"] >= clean["tmin"]).all()


def test_profile_and_iqr():
    s = pd.Series([1, 2, 3, 4, 5, 100.0])
    n, lo, hi = iqr_outliers(s)
    assert n == 1 and hi < 100
    p = profile(pd.DataFrame({"a": [1, 1, np.nan], "b": ["x", "x", "y"]}))
    assert p["duplicate_rows"] == 1 and p["column_stats"][0]["missing_pct"] == pytest.approx(33.33, 0.01)


def test_auto_chart_selection():
    assert auto_chart_type(pd.DataFrame({"district": ["a", "b"], "rain": [1, 2]})) == "bar"
    assert auto_chart_type(pd.DataFrame({"month": range(1, 13), "rain": range(12)})) == "line"
    assert auto_chart_type(pd.DataFrame({"x": range(50), "y": range(50)})) == "scatter"
    assert auto_chart_type(pd.DataFrame({"v": [1]})) == "table"
