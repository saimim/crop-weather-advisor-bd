"""Check a district boundary GeoJSON before using it for the choropleth map.

    python scripts/check_geojson.py data/geo/bd_districts.geojson ADM2_EN

Prints which property holds district names and whether every feature matches one of the 64 districts.
"""

import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401

from backend.config import SETTINGS
from backend.districts import DISTRICT_NAMES, resolve_district

if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else SETTINGS.geojson_path
    field = sys.argv[2] if len(sys.argv) > 2 else SETTINGS.geojson_name_field
    if not path.exists():
        print(f"File not found: {path}\nSee docs/DATA_SOURCES.md for where to download district boundaries.")
        sys.exit(1)
    gj = json.loads(path.read_text(encoding="utf-8"))
    feats = gj.get("features", [])
    print(f"{len(feats)} features in {path}")
    if feats:
        print("Properties of the first feature:", list(feats[0].get("properties", {}).keys()))
    matched, unmatched = set(), []
    for f in feats:
        raw = str(f.get("properties", {}).get(field, ""))
        d = resolve_district(raw)
        (matched.add(d) if d else unmatched.append(raw))
    print(f"Matched {len(matched)}/64 districts using field '{field}'")
    if unmatched:
        print("Unmatched names:", unmatched[:20])
    missing = sorted(set(DISTRICT_NAMES) - matched)
    if missing:
        print("Districts without a shape:", missing)
    if len(matched) == 64:
        print("\nAll good. Set in .env:\n  GEOJSON_PATH=" + str(path) + f"\n  GEOJSON_NAME_FIELD={field}")
