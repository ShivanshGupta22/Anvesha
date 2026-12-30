"""T06B: Organizer-supplied CSV/GeoJSON importer with schema check and source label."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point


def import_organizer_file(
    path: Path,
    source_label: str = "organizer_supplied",
    required_columns: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Load an organizer CSV or GeoJSON, validate required columns, and attach provenance."""
    suffix = path.suffix.lower()
    if suffix in {".geojson", ".json", ".gpkg"}:
        gdf = gpd.read_file(path)
    elif suffix == ".csv":
        df = pd.read_csv(path)
        lon_col = next((c for c in df.columns if c.lower() in {"lon", "lng", "longitude"}), None)
        lat_col = next((c for c in df.columns if c.lower() in {"lat", "latitude"}), None)
        if lon_col and lat_col:
            geom = [Point(float(x), float(y)) for x, y in zip(df[lon_col], df[lat_col])]
            gdf = gpd.GeoDataFrame(df, geometry=geom, crs="OGC:CRS84")
        else:
            gdf = gpd.GeoDataFrame(df, geometry=None)
    else:
        raise ValueError(f"Unsupported organizer file format: {suffix}")

    missing = [c for c in required_columns if c not in gdf.columns]
    if missing:
        raise ValueError(f"Missing required columns in {path.name}: {missing}")

    gdf["source"] = source_label
    return {
        "data": gdf,
        "rows": len(gdf),
        "source": source_label,
        "columns": list(gdf.columns),
    }
