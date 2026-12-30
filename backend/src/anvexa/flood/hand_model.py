"""T13: Euclidean-nearest-channel HAND approximation using rasterio + scipy.spatial.cKDTree.

Approximation note:
This module computes Height Above Nearest Drainage (HAND) using Euclidean nearest-channel
distance in a metric projected CRS (no ``pysheds`` / D8 flow-accumulation routing).
That is a deliberate lightweight approximation for memory-bounded offline runs.
For bridge ways (Trap T-6), ``hand_m`` MUST be computed as the minimum HAND of both
approach end nodes, never from the elevated bridge deck surface elevation.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.windows import Window, from_bounds
from scipy.ndimage import label as nd_label
from scipy.spatial import cKDTree
from shapely.geometry import LineString

_NON_RIVER_WATERWAYS = {"canal", "drain", "ditch", "stream"}
_RIVER_WATERWAYS = {"river"}
_DEFAULT_APPROACH_DISTANCES_M = (30.0, 60.0, 100.0)


@dataclass(frozen=True)
class ApproachHandResult:
    """Result of resampling HAND along a bridge's approach roads."""

    hand_m: float
    hand_unreliable: bool
    reason: str
    sampled_values_m: tuple[float, ...]
    sampled_distances_m: tuple[float, ...]
    n_positive: int
    n_zero: int
    n_nonfinite: int
    sample_method: str


def sample_dem_window(
    dem_tif: Path,
    bbox: tuple[float, float, float, float],
) -> tuple[np.ndarray, rasterio.Affine, float | None]:
    """Window-read a single-band DEM GeoTIFF for ``bbox``."""
    min_lon, min_lat, max_lon, max_lat = bbox
    with rasterio.open(dem_tif) as src:
        raw = from_bounds(min_lon, min_lat, max_lon, max_lat, src.transform)
        col0 = max(0, int(math.floor(raw.col_off)))
        row0 = max(0, int(math.floor(raw.row_off)))
        col1 = min(src.width, int(math.ceil(raw.col_off + raw.width)))
        row1 = min(src.height, int(math.ceil(raw.row_off + raw.height)))
        if col1 <= col0 or row1 <= row0:
            return np.zeros((0, 0), dtype=np.float32), src.transform, src.nodata
        win = Window(col0, row0, col1 - col0, row1 - row0)
        arr = src.read(1, window=win).astype(np.float32)
        transform = src.window_transform(win)
        nodata = src.nodata
    if nodata is not None:
        arr = np.where(arr == float(nodata), np.nan, arr)
    return arr, transform, nodata


def sample_dem_points(
    dem_tif: Path,
    lons: np.ndarray,
    lats: np.ndarray,
) -> np.ndarray:
    """Sample DEM elevations at ``(lon, lat)`` points using a clipped window read."""
    lons = np.asarray(lons, dtype=np.float64)
    lats = np.asarray(lats, dtype=np.float64)
    if len(lons) == 0:
        return np.zeros(0, dtype=np.float32)

    pad = 0.002
    bbox = (float(lons.min() - pad), float(lats.min() - pad), float(lons.max() + pad), float(lats.max() + pad))
    arr, transform, _nodata = sample_dem_window(dem_tif, bbox)
    if arr.size == 0:
        return np.full(len(lons), np.nan, dtype=np.float32)

    h, w = arr.shape
    rows, cols = rasterio.transform.rowcol(transform, lons, lats)
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    in_bounds = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
    out = np.full(len(lons), np.nan, dtype=np.float32)
    out[in_bounds] = arr[rows[in_bounds], cols[in_bounds]]
    return out


def compute_hand_euclidean(
    query_xy: np.ndarray,
    query_elev_m: np.ndarray,
    channel_xy: np.ndarray,
    channel_elev_m: np.ndarray,
) -> np.ndarray:
    """Compute Euclidean-nearest-channel HAND in metres (float32).

    # ponytail: uses Euclidean cKDTree nearest-channel lookup instead of hydrological D8
    flow-path tracing (no pysheds dependency, O(N log M) speed, bounded RAM).
    Channel points queried against themselves yield HAND == 0.0.
    """
    q_xy = np.asarray(query_xy, dtype=np.float64)
    q_el = np.asarray(query_elev_m, dtype=np.float32)
    c_xy = np.asarray(channel_xy, dtype=np.float64)
    c_el = np.asarray(channel_elev_m, dtype=np.float32)

    n = len(q_xy)
    if n == 0:
        return np.zeros(0, dtype=np.float32)

    valid_c = np.isfinite(c_el) & np.all(np.isfinite(c_xy), axis=1)
    if not valid_c.any():
        return np.full(n, np.nan, dtype=np.float32)

    tree = cKDTree(c_xy[valid_c])
    _dist, idx = tree.query(q_xy, k=1)
    ref_el = c_el[valid_c][idx]
    hand = q_el - ref_el
    hand = np.where(np.isfinite(hand), np.maximum(0.0, hand), np.nan)
    return hand.astype(np.float32)


def assign_bridge_approach_hand(
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    node_hand_m: np.ndarray,
    is_bridge: np.ndarray | None = None,
) -> np.ndarray:
    """Assign edge ``hand_m`` using the minimum HAND of both endpoint nodes (Trap T-6).

    For bridge edges, taking ``min(node_hand[u], node_hand[v])`` avoids the DSM trap
    where elevated bridge decks look artificially dry above flood stage.
    Non-bridge edges also default to the minimum finite endpoint HAND for conservatism.
    """
    _ = is_bridge
    u = np.asarray(edge_u, dtype=np.int32)
    v = np.asarray(edge_v, dtype=np.int32)
    nh = np.asarray(node_hand_m, dtype=np.float32)
    hu = nh[u]
    hv = nh[v]
    with np.errstate(invalid="ignore"):
        both_nan = np.isnan(hu) & np.isnan(hv)
        out = np.fmin(hu, hv)
        out = np.where(both_nan, np.nan, out)
    return out.astype(np.float32)


def _empty_channel_points() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return np.zeros((0, 2), dtype=np.float64), np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)


def sample_channel_points_from_waterways(
    waterways_gdf: gpd.GeoDataFrame,
    spacing_m: float = 50.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Densify river/canal LineStrings and return ``(metric_xy, lons, lats)``."""
    if len(waterways_gdf) == 0:
        return _empty_channel_points()

    metric_crs = (
        waterways_gdf.crs
        if (waterways_gdf.crs is not None and waterways_gdf.crs.is_projected)
        else waterways_gdf.estimate_utm_crs()
    )
    ww_m = waterways_gdf.to_crs(metric_crs) if waterways_gdf.crs is not None else waterways_gdf
    pts_m: list[tuple[float, float]] = []
    for geom in ww_m.geometry:
        if geom is None or geom.is_empty:
            continue
        lines = [geom] if isinstance(geom, LineString) else list(getattr(geom, "geoms", []))
        for ln in lines:
            if not isinstance(ln, LineString) or ln.length == 0:
                continue
            n_pts = max(2, int(np.ceil(ln.length / max(spacing_m, 1.0))) + 1)
            for d in np.linspace(0.0, ln.length, n_pts):
                p = ln.interpolate(float(d))
                pts_m.append((p.x, p.y))

    if not pts_m:
        return _empty_channel_points()

    xy = np.asarray(pts_m, dtype=np.float64)
    g_pts = gpd.GeoSeries.from_xy(xy[:, 0], xy[:, 1], crs=metric_crs).to_crs("OGC:CRS84")
    return xy, g_pts.x.to_numpy(dtype=np.float64), g_pts.y.to_numpy(dtype=np.float64)


def filter_river_waterways(
    waterways_gdf: gpd.GeoDataFrame,
    named_rivers: Iterable[str] = (),
    *,
    river_only: bool = True,
) -> gpd.GeoDataFrame:
    """Filter waterways to mainstem rivers (excluding elevated canals when ``river_only=True``)."""
    if len(waterways_gdf) == 0:
        return waterways_gdf.iloc[0:0]
    ww_type = waterways_gdf["waterway"].fillna("").astype(str).str.strip().str.lower()
    if "name" in waterways_gdf.columns:
        ww_name = waterways_gdf["name"].fillna("").astype(str).str.strip().str.lower()
    else:
        ww_name = None
    named_low = {r.strip().lower() for r in named_rivers if r and r.strip()}
    is_river = ww_type.isin(_RIVER_WATERWAYS)
    if ww_name is not None and named_low:
        name_hit = ww_name.map(lambda s: any(r in s for r in named_low))
        if river_only:
            mask = is_river | (~ww_type.isin(_NON_RIVER_WATERWAYS) & name_hit)
        else:
            mask = is_river | ww_type.isin({"canal"}) | name_hit
    else:
        mask = is_river if river_only else (is_river | ww_type.isin({"canal"}))
    return waterways_gdf.loc[mask] if bool(mask.any()) else waterways_gdf.iloc[0:0]


def sample_hand_raster_at_points(
    hand_grid: np.ndarray,
    transform: rasterio.Affine,
    xs: np.ndarray,
    ys: np.ndarray,
) -> np.ndarray:
    """Sample a 2D HAND grid at coordinate arrays ``(xs, ys)`` via nearest pixel lookup."""
    xa = np.asarray(xs, dtype=np.float64)
    ya = np.asarray(ys, dtype=np.float64)
    if len(xa) == 0:
        return np.zeros(0, dtype=np.float32)
    h, w = hand_grid.shape
    if h == 0 or w == 0:
        return np.full(len(xa), np.nan, dtype=np.float32)
    rows, cols = rasterio.transform.rowcol(transform, xa, ya)
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    valid = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
    out = np.full(len(xa), np.nan, dtype=np.float32)
    out[valid] = hand_grid[rows[valid], cols[valid]]
    return out


def compute_hand_raster(
    dem_tif: Path,
    bbox: tuple[float, float, float, float],
    waterways_gdf: gpd.GeoDataFrame,
    *,
    named_rivers: Iterable[str] = (),
    river_only: bool = True,
    channel_spacing_m: float = 30.0,
) -> tuple[np.ndarray, np.ndarray, rasterio.Affine, object]:
    """Compute a 2D Euclidean-nearest-channel HAND raster and river channel mask for ``bbox``.

    Returns ``(hand_grid, channel_mask, transform, metric_crs)`` where ``hand_grid`` is
    ``float32`` metres aligned with the DEM window and ``channel_mask`` is a boolean array
    rasterized with ``all_touched=True`` from the filtered river waterways.
    """
    dem_arr, transform, _nodata = sample_dem_window(dem_tif, bbox)
    h, w = dem_arr.shape
    empty_mask = np.zeros((h, w), dtype=bool)
    if h == 0 or w == 0 or len(waterways_gdf) == 0:
        return np.full((h, w), np.nan, dtype=np.float32), empty_mask, transform, None

    river_ww = filter_river_waterways(waterways_gdf, named_rivers=named_rivers, river_only=river_only)
    if len(river_ww) == 0:
        return np.full((h, w), np.nan, dtype=np.float32), empty_mask, transform, None

    metric_crs = (
        river_ww.crs
        if (river_ww.crs is not None and river_ww.crs.is_projected)
        else river_ww.estimate_utm_crs()
    )
    river_ll = river_ww.to_crs("OGC:CRS84") if river_ww.crs is not None else river_ww
    geoms = [g for g in river_ll.geometry if g is not None and not g.is_empty]
    if not geoms:
        return np.full((h, w), np.nan, dtype=np.float32), empty_mask, transform, metric_crs

    channel_mask = rasterize(
        [(g, 1) for g in geoms],
        out_shape=(h, w),
        transform=transform,
        fill=0,
        all_touched=True,
        dtype=np.uint8,
    ).astype(bool)

    c_xy, c_lon, c_lat = sample_channel_points_from_waterways(river_ww, spacing_m=channel_spacing_m)
    c_el = sample_dem_points(dem_tif, c_lon, c_lat)

    cols = np.arange(w, dtype=np.float64) + 0.5
    rows = np.arange(h, dtype=np.float64) + 0.5
    lons = transform.c + cols * transform.a
    lats = transform.f + rows * transform.e
    grid_lon, grid_lat = np.meshgrid(lons, lats)

    from pyproj import Transformer

    tr = Transformer.from_crs("OGC:CRS84", metric_crs, always_xy=True)
    gx, gy = tr.transform(grid_lon.ravel(), grid_lat.ravel())
    query_xy = np.column_stack([np.asarray(gx, dtype=np.float64), np.asarray(gy, dtype=np.float64)])
    hand_flat = compute_hand_euclidean(query_xy, dem_arr.ravel(), c_xy, c_el)
    hand_grid = hand_flat.reshape((h, w)).astype(np.float32)
    return hand_grid, channel_mask, transform, metric_crs


def compute_raw_inundation_mask(hand_grid: np.ndarray, stage_m: float) -> np.ndarray:
    """Return raw ``HAND <= stage_m`` boolean mask (all False when ``stage_m <= 0``)."""
    hg = np.asarray(hand_grid, dtype=np.float32)
    if float(stage_m) <= 0.0 or hg.size == 0:
        return np.zeros(hg.shape, dtype=bool)
    return np.isfinite(hg) & (hg <= float(stage_m))


def compute_connected_inundation_mask(
    hand_grid: np.ndarray,
    stage_m: float,
    channel_mask: np.ndarray,
    *,
    connectivity: int = 8,
) -> np.ndarray:
    """Return boolean inundation mask keeping ONLY components touching ``channel_mask``.

    Uses ``scipy.ndimage.label`` on ``HAND <= stage_m`` and filters out isolated
    low-lying depressions/ponds disconnected from the river channel network.
    """
    raw = compute_raw_inundation_mask(hand_grid, stage_m)
    ch = np.asarray(channel_mask, dtype=bool)
    if ch.shape != raw.shape:
        raise ValueError(f"channel_mask shape {ch.shape} != hand_grid shape {raw.shape}")
    if not bool(raw.any()) or not bool(ch.any()):
        return np.zeros(raw.shape, dtype=bool)

    if connectivity == 8:
        structure = np.ones((3, 3), dtype=np.uint8)
    elif connectivity == 4:
        structure = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
    else:
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity}")

    labeled, n_comp = nd_label(raw, structure=structure)
    if n_comp == 0:
        return np.zeros(raw.shape, dtype=bool)

    touching_labels = np.unique(labeled[raw & ch])
    touching_labels = touching_labels[touching_labels > 0]
    if touching_labels.size == 0:
        return np.zeros(raw.shape, dtype=bool)

    keep = np.zeros(n_comp + 1, dtype=bool)
    keep[touching_labels] = True
    return keep[labeled]


def raster_pixel_areas_km2(
    shape: tuple[int, int],
    transform: rasterio.Affine,
    *,
    is_geographic: bool = True,
) -> np.ndarray:
    """Return 2D array of pixel areas in km^2 matching ``shape = (height, width)``."""
    h, w = shape
    if h == 0 or w == 0:
        return np.zeros((h, w), dtype=np.float64)
    if not is_geographic:
        px_km2 = abs(float(transform.a) * float(transform.e)) / 1_000_000.0
        return np.full((h, w), px_km2, dtype=np.float64)
    row_lats = transform.f + (np.arange(h, dtype=np.float64) + 0.5) * transform.e
    dy_km = abs(float(transform.e)) * 110.574
    dx_km = abs(float(transform.a)) * 111.320 * np.cos(np.radians(row_lats))
    row_area = np.abs(dx_km * dy_km)
    return np.repeat(row_area[:, np.newaxis], w, axis=1)


def _walk_graph_approach(
    start_node: int,
    exclude_nodes: set[int],
    adj: Sequence[Sequence[tuple[int, float]]],
    node_xy: np.ndarray,
    distances_m: tuple[float, ...],
) -> tuple[list[tuple[float, float]], list[float], bool]:
    """BFS/walk outward from ``start_node`` along non-bridge edges to sample distances."""
    if not distances_m or start_node < 0 or start_node >= len(node_xy):
        return [], [], False

    max_d = max(distances_m)
    targets = sorted(distances_m)
    found_pts: dict[float, tuple[float, float]] = {}

    # Dijkstra min-heap over cumulative path distance from start_node (short paths <= 100 m)
    start = int(start_node)
    heap: list[tuple[float, int, int]] = [(0.0, start, -1)]
    best_dist: dict[int, float] = {start: 0.0}
    found_edge_d: dict[float, float] = {}

    while heap:
        dist_so_far, cur, prev = heapq.heappop(heap)
        if dist_so_far > best_dist.get(cur, math.inf):
            continue
        if dist_so_far >= max_d:
            break
        for nxt, seg_len in adj[cur]:
            if nxt in exclude_nodes or nxt == start or nxt == prev or seg_len <= 0.0:
                continue
            new_d = dist_so_far + float(seg_len)
            cx, cy = float(node_xy[cur, 0]), float(node_xy[cur, 1])
            nx, ny = float(node_xy[nxt, 0]), float(node_xy[nxt, 1])
            for t in targets:
                if dist_so_far < t <= new_d:
                    prev_ed = found_edge_d.get(t, math.inf)
                    if new_d < prev_ed:
                        frac = (t - dist_so_far) / float(seg_len)
                        found_pts[t] = (cx + frac * (nx - cx), cy + frac * (ny - cy))
                        found_edge_d[t] = new_d
            if new_d < max_d and new_d < best_dist.get(nxt, math.inf):
                best_dist[nxt] = new_d
                heapq.heappush(heap, (new_d, nxt, cur))

    pts = [found_pts[t] for t in targets if t in found_pts]
    dists = [t for t in targets if t in found_pts]
    return pts, dists, len(pts) == len(targets)


def trace_approach_points_from_graph(
    u_node: int,
    v_node: int,
    adj: Sequence[Sequence[tuple[int, float]]],
    node_xy: np.ndarray,
    distances_m: Sequence[float] = _DEFAULT_APPROACH_DISTANCES_M,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Return ``(sample_xy, sample_dists_m, sample_method)`` for both ends of a bridge edge.

    Always includes both bridge end nodes at distance ``0.0`` m, then traces
    ``distances_m`` (default 30, 60, 100 m) back along connected non-bridge road
    edges in ``adj``. Any distance not reached along the road graph falls back
    to straight-line outward extension along the bridge deck axis.
    """
    dists_t = tuple(float(d) for d in distances_m if float(d) > 0.0)
    u_xy = np.asarray(node_xy[int(u_node)], dtype=np.float64)
    v_xy = np.asarray(node_xy[int(v_node)], dtype=np.float64)

    vec = v_xy - u_xy
    span = float(np.hypot(vec[0], vec[1]))
    unit = (vec / span) if span > 1e-6 else np.array([1.0, 0.0], dtype=np.float64)

    pts: list[tuple[float, float]] = [(float(u_xy[0]), float(u_xy[1])), (float(v_xy[0]), float(v_xy[1]))]
    dists: list[float] = [0.0, 0.0]

    exclude_u = {int(v_node)}
    exclude_v = {int(u_node)}
    u_pts, u_dists, u_full = _walk_graph_approach(int(u_node), exclude_u, adj, node_xy, dists_t)
    v_pts, v_dists, v_full = _walk_graph_approach(int(v_node), exclude_v, adj, node_xy, dists_t)

    pts.extend(u_pts)
    dists.extend(u_dists)
    pts.extend(v_pts)
    dists.extend(v_dists)

    used_fallback = False
    u_have = set(u_dists)
    v_have = set(v_dists)
    for d in dists_t:
        if d not in u_have:
            ext = u_xy - unit * d
            pts.append((float(ext[0]), float(ext[1])))
            dists.append(d)
            used_fallback = True
        if d not in v_have:
            ext = v_xy + unit * d
            pts.append((float(ext[0]), float(ext[1])))
            dists.append(d)
            used_fallback = True

    if u_full and v_full:
        method = "graph_approach"
    elif (u_pts or v_pts) and used_fallback:
        method = "graph_approach+deck_ext_fallback"
    else:
        method = "deck_ext_fallback"

    return np.asarray(pts, dtype=np.float64), np.asarray(dists, dtype=np.float64), method


def resample_single_bridge_approach_hand(
    sample_xy: np.ndarray,
    sample_dists_m: Sequence[float],
    sample_hand_fn: Callable[[np.ndarray], np.ndarray],
    *,
    zero_tol_m: float = 0.0,
    min_plausible_m: float | None = None,
    sample_method: str = "custom",
) -> ApproachHandResult:
    """Select the minimum plausible positive HAND value across bridge endpoints & approaches.

    Zeros (``<= zero_tol_m``) caused by channel-pixel misalignment and non-finite
    values are ignored. When all samples are zero or non-finite, returns
    ``hand_m = nan`` and ``hand_unreliable = True`` with an explicit reason string.
    """
    xy = np.asarray(sample_xy, dtype=np.float64)
    dists = tuple(float(d) for d in sample_dists_m)
    if len(xy) == 0:
        return ApproachHandResult(
            hand_m=math.nan,
            hand_unreliable=True,
            reason="all_samples_empty: no endpoint or approach coordinates provided",
            sampled_values_m=(),
            sampled_distances_m=(),
            n_positive=0,
            n_zero=0,
            n_nonfinite=0,
            sample_method=sample_method,
        )

    vals = np.asarray(sample_hand_fn(xy), dtype=np.float64).ravel()
    if len(vals) != len(xy):
        raise ValueError(f"sample_hand_fn returned {len(vals)} values for {len(xy)} points")

    n_nonfinite = int((~np.isfinite(vals)).sum())
    finite_vals = vals[np.isfinite(vals)]
    n_zero = int((finite_vals <= float(zero_tol_m)).sum())
    pos_mask = finite_vals > float(zero_tol_m)
    if min_plausible_m is not None:
        pos_mask &= finite_vals >= float(min_plausible_m)
    pos_vals = finite_vals[pos_mask]
    n_positive = int(pos_vals.size)

    vals_tuple = tuple(round(float(v), 4) if np.isfinite(v) else math.nan for v in vals)
    if n_positive == 0:
        reason = (
            f"all_samples_zero_or_nonfinite: n_total={len(vals)}, "
            f"n_zero={n_zero}, n_nonfinite={n_nonfinite}, method={sample_method}"
        )
        return ApproachHandResult(
            hand_m=math.nan,
            hand_unreliable=True,
            reason=reason,
            sampled_values_m=vals_tuple,
            sampled_distances_m=dists,
            n_positive=0,
            n_zero=n_zero,
            n_nonfinite=n_nonfinite,
            sample_method=sample_method,
        )

    best_hand = float(np.min(pos_vals))
    reason = (
        f"fixed_from_approach_resample: min_positive={best_hand:.3f}m "
        f"(n_pos={n_positive}, n_zero_ignored={n_zero}, n_nonfinite={n_nonfinite}, method={sample_method})"
    )
    return ApproachHandResult(
        hand_m=best_hand,
        hand_unreliable=False,
        reason=reason,
        sampled_values_m=vals_tuple,
        sampled_distances_m=dists,
        n_positive=n_positive,
        n_zero=n_zero,
        n_nonfinite=n_nonfinite,
        sample_method=sample_method,
    )


def resample_bridge_endpoints_hand(
    u_xy: tuple[float, float],
    v_xy: tuple[float, float],
    sample_hand_fn: Callable[[np.ndarray], np.ndarray],
    *,
    distances_m: Sequence[float] = _DEFAULT_APPROACH_DISTANCES_M,
    zero_tol_m: float = 0.0,
) -> ApproachHandResult:
    """Convenience wrapper that extends along bridge deck axis at ``distances_m`` (30, 60, 100 m)."""
    u = np.asarray(u_xy, dtype=np.float64)
    v = np.asarray(v_xy, dtype=np.float64)
    vec = v - u
    span = float(np.hypot(vec[0], vec[1]))
    unit = (vec / span) if span > 1e-6 else np.array([1.0, 0.0], dtype=np.float64)

    pts: list[tuple[float, float]] = [(float(u[0]), float(u[1])), (float(v[0]), float(v[1]))]
    dists: list[float] = [0.0, 0.0]
    for d in distances_m:
        df = float(d)
        if df <= 0.0:
            continue
        pu = u - unit * df
        pv = v + unit * df
        pts.append((float(pu[0]), float(pu[1])))
        dists.append(df)
        pts.append((float(pv[0]), float(pv[1])))
        dists.append(df)

    return resample_single_bridge_approach_hand(
        np.asarray(pts, dtype=np.float64),
        dists,
        sample_hand_fn,
        zero_tol_m=zero_tol_m,
        sample_method="deck_ext_fallback",
    )
