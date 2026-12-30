"""T10: Windowed WorldPop raster aggregation to H3 hexagons (res 8/9) + optional ward join."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import geopandas as gpd
import h3
import numpy as np
import rasterio
from rasterio.errors import WindowError
from rasterio.windows import from_bounds
from shapely.geometry import Point, Polygon

AggregationMethod = Literal["centroid", "proportional"]


def _pixel_polygon(transform: rasterio.Affine, row: int, col: int) -> Polygon:
    """Return the geographic (lon, lat) polygon covering raster cell (row, col)."""
    x0, y0 = transform @ (col, row)
    x1, y1 = transform @ (col + 1, row + 1)
    return Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


def _candidate_disk_radius(transform: rasterio.Affine, lat_deg: float, resolution: int) -> int:
    """Choose an H3 grid-disk radius guaranteed to cover a single raster pixel."""
    px_lon = abs(float(transform.a)) + abs(float(transform.b))
    px_lat = abs(float(transform.d)) + abs(float(transform.e))
    cos_lat = max(abs(math.cos(math.radians(lat_deg))), 1e-6)
    dx_m = px_lon * 111_320.0 * cos_lat
    dy_m = px_lat * 110_574.0
    half_diag_m = 0.5 * math.hypot(dx_m, dy_m)
    edge_m = float(h3.average_hexagon_edge_length(resolution, unit="m"))
    # Center-to-neighbor spacing on H3 grid is sqrt(3) * edge_length; add +1 cell safety margin.
    return max(1, int(math.ceil(half_diag_m / (math.sqrt(3.0) * edge_m))) + 1)


def _cell_polygon(hx: str, cache: dict[str, Polygon]) -> Polygon:
    poly = cache.get(hx)
    if poly is None:
        # h3.cell_to_boundary returns (lat, lon) tuples; swap for GeoJSON (lon, lat).
        poly = Polygon([(lon, lat) for lat, lon in h3.cell_to_boundary(hx)])
        cache[hx] = poly
    return poly


def check_population_conservation(
    hex_pop_sum: float,
    raster_pop_sum: float,
    tol: float = 0.01,
) -> float:
    """Return relative conservation error |hex_sum - raster_sum| / raster_sum and raise if > tol."""
    if raster_pop_sum <= 0.0:
        if abs(hex_pop_sum) > 1e-6:
            raise ValueError(
                f"Population conservation violated: raster sum is {raster_pop_sum}, hex sum is {hex_pop_sum}"
            )
        return 0.0
    rel_err = abs(float(hex_pop_sum) - float(raster_pop_sum)) / float(raster_pop_sum)
    if rel_err > tol:
        raise ValueError(
            f"Population conservation violated: hex_sum={hex_pop_sum:.6f}, "
            f"raster_sum={raster_pop_sum:.6f}, rel_err={rel_err:.6%} > tol={tol:.6%}"
        )
    return rel_err


def aggregate_worldpop_to_h3(
    worldpop_tif: Path,
    bbox: tuple[float, float, float, float],
    resolution: int = 8,
    wards_gdf: gpd.GeoDataFrame | None = None,
    *,
    method: AggregationMethod = "centroid",
    conservation_tol: float | None = 0.01,
) -> gpd.GeoDataFrame:
    """Window-read a population raster for ``bbox`` and sum float people into H3 cells.

    Parameters
    ----------
    worldpop_tif:
        Path to population raster (e.g., 1 km or 100 m GeoTIFF).
    bbox:
        ``(min_lon, min_lat, max_lon, max_lat)`` clipping bounds.
    resolution:
        Target H3 resolution (e.g., 8 or 9).
    wards_gdf:
        Optional ward polygons for centroid-within ward assignment.
    method:
        ``"centroid"`` (default, backwards-compatible) assigns each pixel to the single
        H3 cell containing its center. ``"proportional"`` distributes each pixel across
        overlapping H3 cells proportionally to intersection area — recommended when target
        H3 cells are finer than the input raster (e.g., 1 km raster -> H3 res 9).
    conservation_tol:
        Maximum allowed relative difference between summed hex population and clipped
        raster sum. Set ``None`` to skip raising.
    """
    if method not in ("centroid", "proportional"):
        raise ValueError(f"Unsupported aggregation method {method!r}; expected 'centroid' or 'proportional'")
    if not (0 <= int(resolution) <= 15):
        raise ValueError(f"Invalid H3 resolution {resolution!r}; expected 0..15")

    min_lon, min_lat, max_lon, max_lat = bbox
    pop_by_hex: dict[str, float] = {}
    hex_poly_cache: dict[str, Polygon] = {}

    with rasterio.open(worldpop_tif) as src:
        win = from_bounds(min_lon, min_lat, max_lon, max_lat, src.transform)
        try:
            win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
        except WindowError:
            win = rasterio.windows.Window(0, 0, 0, 0)
        if win.width <= 0 or win.height <= 0:
            empty = gpd.GeoDataFrame(
                columns=["hex_idx", "hex_id", "population", "ward_id", "geometry"],
                geometry="geometry",
                crs="OGC:CRS84",
            )
            empty.attrs["raster_pop_sum"] = 0.0
            empty.attrs["hex_pop_sum"] = 0.0
            empty.attrs["conservation_rel_err"] = 0.0
            empty.attrs["aggregation_method"] = method
            empty.attrs["resolution"] = int(resolution)
            empty.attrs["valid_pixels"] = 0
            return empty
        arr = src.read(1, window=win).astype(np.float64)
        transform = src.window_transform(win)
        nodata = src.nodata

    valid = np.isfinite(arr) & (arr > 0.0)
    if nodata is not None:
        valid &= arr != float(nodata)

    rows, cols = np.nonzero(valid)
    vals = arr[rows, cols]
    raster_pop_sum = float(np.sum(vals))
    if rows.size > 0:
        xs, ys = rasterio.transform.xy(transform, rows, cols, offset="center")
        if method == "centroid":
            for lon, lat, pop in zip(xs, ys, vals):
                hx = h3.latlng_to_cell(float(lat), float(lon), resolution)
                pop_by_hex[hx] = pop_by_hex.get(hx, 0.0) + float(pop)
        else:
            mid_lat = float(np.mean(ys))
            ring_k = _candidate_disk_radius(transform, mid_lat, resolution)
            for r, c, lon, lat, pop in zip(rows, cols, xs, ys, vals):
                pop_f = float(pop)
                center_hx = h3.latlng_to_cell(float(lat), float(lon), resolution)
                px_poly = _pixel_polygon(transform, int(r), int(c))
                overlaps: list[tuple[str, float]] = []
                total_area = 0.0
                for cand_hx in h3.grid_disk(center_hx, ring_k):
                    h_poly = _cell_polygon(cand_hx, hex_poly_cache)
                    if not px_poly.intersects(h_poly):
                        continue
                    area = float(px_poly.intersection(h_poly).area)
                    if area > 0.0:
                        overlaps.append((cand_hx, area))
                        total_area += area
                if total_area > 0.0:
                    inv_area = 1.0 / total_area
                    for cand_hx, area in overlaps:
                        pop_by_hex[cand_hx] = pop_by_hex.get(cand_hx, 0.0) + pop_f * (area * inv_area)
                else:
                    pop_by_hex[center_hx] = pop_by_hex.get(center_hx, 0.0) + pop_f

    records = []
    for idx, (hx, pop) in enumerate(sorted(pop_by_hex.items())):
        poly = hex_poly_cache.get(hx)
        if poly is None:
            ring = [(lon, lat) for lat, lon in h3.cell_to_boundary(hx)]
            poly = Polygon(ring)
        records.append(
            {
                "hex_idx": np.int32(idx),
                "hex_id": hx,
                "population": float(pop),
                "geometry": poly,
            }
        )

    if not records:
        empty = gpd.GeoDataFrame(
            columns=["hex_idx", "hex_id", "population", "ward_id", "geometry"],
            geometry="geometry",
            crs="OGC:CRS84",
        )
        empty.attrs["raster_pop_sum"] = raster_pop_sum
        empty.attrs["hex_pop_sum"] = 0.0
        empty.attrs["conservation_rel_err"] = check_population_conservation(0.0, raster_pop_sum, conservation_tol) if conservation_tol is not None else 0.0
        empty.attrs["aggregation_method"] = method
        empty.attrs["resolution"] = int(resolution)
        empty.attrs["valid_pixels"] = int(rows.size)
        return empty

    gdf = gpd.GeoDataFrame(records, geometry="geometry", crs="OGC:CRS84")
    hex_pop_sum = float(gdf["population"].sum())
    rel_err = (
        check_population_conservation(hex_pop_sum, raster_pop_sum, conservation_tol)
        if conservation_tol is not None
        else (abs(hex_pop_sum - raster_pop_sum) / raster_pop_sum if raster_pop_sum > 0.0 else 0.0)
    )
    if wards_gdf is not None and len(wards_gdf) > 0:
        w = wards_gdf.to_crs("OGC:CRS84") if wards_gdf.crs is not None else wards_gdf
        name_col = next((c for c in ("ward_id", "ward", "NAME", "name", "prabhag") if c in w.columns), None)
        centers = [Point(lon, lat) for lat, lon in (h3.cell_to_latlng(hx) for hx in gdf["hex_id"])]
        centroids = gpd.GeoDataFrame({"hex_id": gdf["hex_id"].to_numpy()}, geometry=centers, crs="OGC:CRS84")
        joined = gpd.sjoin(
            centroids[["hex_id", "geometry"]],
            w[[name_col, "geometry"]] if name_col else w[["geometry"]],
            how="left",
            predicate="within",
        )
        joined = joined.drop_duplicates(subset=["hex_id"]).set_index("hex_id")
        if name_col:
            gdf["ward_id"] = gdf["hex_id"].map(joined[name_col]).fillna("").astype(str)
        else:
            gdf["ward_id"] = gdf["hex_id"].map(joined["index_right"]).fillna(-1).astype(str)
    else:
        gdf["ward_id"] = ""

    gdf.attrs["raster_pop_sum"] = raster_pop_sum
    gdf.attrs["hex_pop_sum"] = hex_pop_sum
    gdf.attrs["conservation_rel_err"] = rel_err
    gdf.attrs["aggregation_method"] = method
    gdf.attrs["resolution"] = int(resolution)
    gdf.attrs["valid_pixels"] = int(rows.size)
    return gdf
