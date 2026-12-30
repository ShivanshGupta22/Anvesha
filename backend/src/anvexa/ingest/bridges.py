"""T08: Classify river_bridge, dry_flyover, and underpass strictly per Rule A2/A3."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Any

import geopandas as gpd
import pandas as pd
from shapely.ops import unary_union

_TRUE_BRIDGE = {"yes", "viaduct", "movable", "cantilever", "arch", "suspension", "low_water_crossing"}
_TRUE_TUNNEL = {"yes", "building_passage", "culvert"}
_RIVER_WATERWAYS = {"river", "canal"}
_STOP_WORDS = {"bridge", "flyover", "road", "marg", "path", "peth", "the", "of"}


def _parse_layer(val: object) -> int:
    try:
        return int(float(str(val).strip()))
    except (TypeError, ValueError):
        return 0


def _is_named_river(name: str, named_rivers_lower: set[str]) -> bool:
    if not name or not named_rivers_lower:
        return False
    low = name.strip().lower()
    return any(r in low for r in named_rivers_lower)


def classify_bridges_and_underpasses(
    ways: gpd.GeoDataFrame,
    waterways: gpd.GeoDataFrame,
    named_rivers: Iterable[str] = (),
    river_buffer_m: float = 40.0,
) -> gpd.GeoDataFrame:
    """Annotate highway ways with bridge/underpass boolean classification columns.

    Rules:
    - Non-highway ways (e.g. railway tunnels) are NEVER classified as highway
      ``river_bridge``, ``dry_flyover``, or ``underpass``.
    - ``river_bridge`` ONLY when a highway way with ``bridge=yes`` (or bridge subtype)
      intersects a metric buffer around a waterway whose ``waterway`` is in
      ``{"river", "canal"}`` OR whose name matches ``named_rivers``.
    - ``dry_flyover`` when a highway way is a bridge and does NOT intersect that river buffer.
    - ``underpass`` ONLY for ``highway=*`` with ``tunnel=yes`` or ``layer < 0``.
    """
    out = ways.copy()
    n = len(out)
    if n == 0:
        out["is_bridge"] = pd.Series(dtype=bool)
        out["is_river_bridge"] = pd.Series(dtype=bool)
        out["is_dry_flyover"] = pd.Series(dtype=bool)
        out["is_underpass"] = pd.Series(dtype=bool)
        out["structure_kind"] = pd.Series(dtype=str)
        return out

    # Auto-detect metric UTM CRS when input is geographic (no hardcoded EPSG).
    metric_crs = out.crs if (out.crs is not None and out.crs.is_projected) else out.estimate_utm_crs()
    ways_m = out.to_crs(metric_crs) if out.crs is not None else out

    named_lower = {r.strip().lower() for r in named_rivers if r and r.strip()}
    river_buf = None
    if len(waterways) > 0:
        ww_type = waterways.get("waterway", pd.Series("", index=waterways.index)).fillna("").astype(str).str.lower()
        ww_name = waterways.get("name", pd.Series("", index=waterways.index)).fillna("").astype(str)
        mask = ww_type.isin(_RIVER_WATERWAYS) | ww_name.map(lambda s: _is_named_river(s, named_lower))
        rivers = waterways.loc[mask]
        if len(rivers) > 0:
            if rivers.crs is None:
                raise ValueError("waterways must have a defined CRS before metric buffering")
            rivers_m = rivers.to_crs(metric_crs)
            river_buf = unary_union(rivers_m.geometry.buffer(float(river_buffer_m)))

    hw_col = out.get("highway", pd.Series("", index=out.index)).fillna("").astype(str).str.strip()
    is_highway = hw_col != ""
    bridge_tag = out.get("bridge", pd.Series("", index=out.index)).fillna("").astype(str).str.strip().str.lower()
    tunnel_tag = out.get("tunnel", pd.Series("", index=out.index)).fillna("").astype(str).str.strip().str.lower()
    layer_val = out.get("layer", pd.Series(0, index=out.index)).map(_parse_layer)

    is_bridge = is_highway & bridge_tag.isin(_TRUE_BRIDGE)
    is_underpass = is_highway & (tunnel_tag.isin(_TRUE_TUNNEL) | (layer_val < 0))

    if river_buf is not None and is_bridge.any():
        hits_river = ways_m.geometry.intersects(river_buf)
    else:
        hits_river = pd.Series(False, index=out.index)

    is_river_bridge = is_bridge & hits_river
    is_dry_flyover = is_bridge & ~hits_river

    kind = pd.Series("road", index=out.index, dtype="object")
    kind = kind.mask(is_underpass, "underpass")
    kind = kind.mask(is_dry_flyover, "dry_flyover")
    kind = kind.mask(is_river_bridge, "river_bridge")

    out["is_bridge"] = is_bridge.astype(bool)
    out["is_river_bridge"] = is_river_bridge.astype(bool)
    out["is_dry_flyover"] = is_dry_flyover.astype(bool)
    out["is_underpass"] = is_underpass.astype(bool)
    out["structure_kind"] = kind
    return out


def _name_tokens(name: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", name.lower()) if t and t not in _STOP_WORDS]


def match_bridge_name(target: str, candidate: str) -> bool:
    """Match abbreviated city-profile bridge names against OSM bridge names via token prefixes."""
    tlow = target.strip().lower()
    clow = candidate.strip().lower()
    if not tlow or not clow:
        return False
    tt = _name_tokens(tlow)
    ct = _name_tokens(clow)
    if not tt or not ct:
        return False
    matched = 0
    for tok in tt:
        if any(tok == c or (len(tok) >= 4 and (c.startswith(tok) or tok.startswith(c))) for c in ct):
            matched += 1
    return matched == len(tt)


def find_asset_threshold_override(
    bridge_name: str,
    asset_thresholds: Sequence[Any],
) -> tuple[str, float, str] | None:
    """Return ``(matched_profile_name, discharge_cusecs, source)`` if a bridge matches an override."""
    if not bridge_name or not asset_thresholds:
        return None
    for item in asset_thresholds:
        if isinstance(item, dict):
            pname = str(item.get("name", ""))
            disch = item.get("discharge_cusecs")
            src = str(item.get("source", "city_profile"))
        else:
            pname = str(getattr(item, "name", ""))
            disch = getattr(item, "discharge_cusecs", None)
            src = str(getattr(item, "source", "city_profile"))
        if pname and disch is not None and match_bridge_name(pname, bridge_name):
            return pname, float(disch), src
    return None
