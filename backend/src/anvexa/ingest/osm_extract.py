"""T07: Streaming OSM PBF extractor via osmium.SimpleHandler + tag coverage report."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import geopandas as gpd
import osmium
import psutil
from shapely.geometry import LineString, Point

HIGHWAY_DRIVABLE = {
    "motorway",
    "motorway_link",
    "trunk",
    "trunk_link",
    "primary",
    "primary_link",
    "secondary",
    "secondary_link",
    "tertiary",
    "tertiary_link",
    "unclassified",
    "residential",
    "living_street",
    "service",
}
HIGHWAY_WALKABLE = HIGHWAY_DRIVABLE | {
    "pedestrian",
    "footway",
    "path",
    "steps",
    "cycleway",
    "track",
}
WATERWAY_KEEP = {"river", "canal", "stream", "drain"}
FACILITY_AMENITIES = {
    "hospital": "hospital",
    "clinic": "hospital",
    "school": "school",
    "marketplace": "market",
    "shelter": "shelter",
}
TRACKED_TAGS = ("lit", "sidewalk", "surface", "wheelchair", "width", "bridge", "tunnel", "layer", "oneway", "name")


def rss_mb() -> float:
    """Return current process RSS in MiB."""
    return psutil.Process().memory_info().rss / (1024 * 1024)


def _in_bbox(lon: float, lat: float, bbox: tuple[float, float, float, float]) -> bool:
    min_lon, min_lat, max_lon, max_lat = bbox
    return min_lon <= lon <= max_lon and min_lat <= lat <= max_lat


class _OSMStreamHandler(osmium.SimpleHandler):
    """Two-pass-free streaming handler using osmium locations=True for ways."""

    def __init__(self, bbox: tuple[float, float, float, float]) -> None:
        super().__init__()
        self.bbox = bbox
        self.ways_road: list[dict[str, Any]] = []
        self.ways_water: list[dict[str, Any]] = []
        self.facilities: list[dict[str, Any]] = []
        self.highway_tag_counts: Counter[str] = Counter()
        self.highway_total = 0

    def node(self, n: osmium.osm.Node) -> None:
        if not n.location.valid():
            return
        lon, lat = n.location.lon, n.location.lat
        if not _in_bbox(lon, lat, self.bbox):
            return
        amenity = n.tags.get("amenity")
        shop = n.tags.get("shop")
        ftype = FACILITY_AMENITIES.get(amenity or "")
        if ftype is None and shop == "supermarket":
            ftype = "market"
        if ftype is None and n.tags.get("emergency") in {"assembly_point", "shelter"}:
            ftype = "shelter"
        if ftype is None:
            return
        self.facilities.append(
            {
                "facility_id": f"{ftype}:{n.id}",
                "osm_id": int(n.id),
                "facility_type": ftype,
                "name": n.tags.get("name", ""),
                "geometry": Point(lon, lat),
            }
        )

    def way(self, w: osmium.osm.Way) -> None:
        hw = w.tags.get("highway")
        ww = w.tags.get("waterway")
        amenity = w.tags.get("amenity")
        if hw is None and ww is None and amenity not in FACILITY_AMENITIES:
            return

        coords: list[tuple[float, float]] = []
        any_inside = False
        for nd in w.nodes:
            if not nd.location.valid():
                continue
            lon, lat = nd.location.lon, nd.location.lat
            coords.append((lon, lat))
            if _in_bbox(lon, lat, self.bbox):
                any_inside = True
        if not any_inside or len(coords) < 2:
            return

        geom = LineString(coords)
        if hw in HIGHWAY_WALKABLE:
            self.highway_total += 1
            for k in TRACKED_TAGS:
                if k in w.tags:
                    self.highway_tag_counts[k] += 1
            tags = dict(w.tags)
            self.ways_road.append(
                {
                    "osm_way_id": int(w.id),
                    "highway": hw,
                    "name": tags.get("name", ""),
                    "bridge": tags.get("bridge", ""),
                    "tunnel": tags.get("tunnel", ""),
                    "layer": tags.get("layer", "0"),
                    "oneway": tags.get("oneway", ""),
                    "lit": tags.get("lit", ""),
                    "surface": tags.get("surface", ""),
                    "sidewalk": tags.get("sidewalk", ""),
                    "wheelchair": tags.get("wheelchair", ""),
                    "width": tags.get("width", ""),
                    "u_node": int(w.nodes[0].ref),
                    "v_node": int(w.nodes[-1].ref),
                    "geometry": geom,
                }
            )
        if ww in WATERWAY_KEEP:
            self.ways_water.append(
                {
                    "osm_way_id": int(w.id),
                    "waterway": ww,
                    "name": w.tags.get("name", ""),
                    "geometry": geom,
                }
            )
        # ponytail: represent polygon/way facilities by centroid of their line vertices.
        if amenity in FACILITY_AMENITIES:
            ftype = FACILITY_AMENITIES[amenity]
            c = geom.centroid
            self.facilities.append(
                {
                    "facility_id": f"{ftype}:w{w.id}",
                    "osm_id": int(w.id),
                    "facility_type": ftype,
                    "name": w.tags.get("name", ""),
                    "geometry": c,
                }
            )


def _empty_gdf(cols: list[str], crs: str = "OGC:CRS84") -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame({c: [] for c in cols}, geometry="geometry", crs=crs)


def extract_osm_pbf(
    pbf_path: Path,
    bbox: tuple[float, float, float, float],
    coverage_out: Path | None = None,
) -> dict[str, Any]:
    """Stream-extract roads, waterways, facilities, and tag coverage from an OSM PBF.

    Uses osmium.SimpleHandler with locations=True (file-backed index not required
    for regional extracts, keeping pure Python memory bounded).
    """
    rss_start = rss_mb()
    handler = _OSMStreamHandler(bbox)
    handler.apply_file(str(pbf_path), locations=True)
    rss_end = rss_mb()

    road_cols = [
        "osm_way_id", "highway", "name", "bridge", "tunnel", "layer",
        "oneway", "lit", "surface", "sidewalk", "wheelchair", "width",
        "u_node", "v_node", "geometry",
    ]
    water_cols = ["osm_way_id", "waterway", "name", "geometry"]
    fac_cols = ["facility_id", "osm_id", "facility_type", "name", "geometry"]

    roads = (
        gpd.GeoDataFrame(handler.ways_road, geometry="geometry", crs="OGC:CRS84")
        if handler.ways_road
        else _empty_gdf(road_cols)
    )
    waterways = (
        gpd.GeoDataFrame(handler.ways_water, geometry="geometry", crs="OGC:CRS84")
        if handler.ways_water
        else _empty_gdf(water_cols)
    )
    facilities = (
        gpd.GeoDataFrame(handler.facilities, geometry="geometry", crs="OGC:CRS84")
        if handler.facilities
        else _empty_gdf(fac_cols)
    )

    total = handler.highway_total
    coverage: dict[str, Any] = {
        "highway_ways": total,
        "waterway_ways": len(waterways),
        "facilities": len(facilities),
        "rss_start_mb": round(rss_start, 2),
        "rss_end_mb": round(rss_end, 2),
        "tag_fraction": {
            k: round(handler.highway_tag_counts[k] / total, 4) if total else 0.0
            for k in TRACKED_TAGS
        },
        "tag_counts": {k: int(handler.highway_tag_counts[k]) for k in TRACKED_TAGS},
    }
    if coverage_out is not None:
        coverage_out.parent.mkdir(parents=True, exist_ok=True)
        coverage_out.write_text(json.dumps(coverage, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "roads": roads,
        "waterways": waterways,
        "facilities": facilities,
        "tag_coverage": coverage,
    }
