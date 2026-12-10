# District boundaries (optional)

Without a boundary file the maps show a dot at each district headquarters. For filled district shapes:

1. Download Bangladesh admin level 2 (district) boundaries as GeoJSON, for example the
   "Bangladesh – Subnational Administrative Boundaries" dataset on the Humanitarian Data Exchange (HDX).
2. Save it here as `bd_districts.geojson` (simplify it with mapshaper.org if it is larger than ~5 MB).
3. Check it: `python scripts/check_geojson.py data/geo/bd_districts.geojson ADM2_EN`
   (replace `ADM2_EN` with the property that holds the district name in your file).
4. Set `GEOJSON_PATH` and `GEOJSON_NAME_FIELD` in `.env` and restart the app.

Old spellings such as Chittagong, Comilla, Bogra, Jessore and Barisal are matched automatically.
