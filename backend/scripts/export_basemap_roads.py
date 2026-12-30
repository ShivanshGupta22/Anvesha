"""Export compact offline street-network basemap JSON per city snapshot.

Uses the compiled CSR vehicle layer (layer == 1) and implied speed (len_m / w_vehicle)
to separate arterial corridors from local streets. City-agnostic: reads crs_epsg from
manifest.json and outputs EPSG:4326 coordinates rounded to 5 decimals (~1 m).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOTS_DIR = ROOT / "data" / "snapshots"


def export_city_basemap(city_id: str) -> dict[str, object]:
    snap_dir = SNAPSHOTS_DIR / city_id
    manifest = json.loads((snap_dir / "manifest.json").read_text(encoding="utf-8"))
    crs_epsg = int(manifest["crs_epsg"])
    transformer = Transformer.from_crs(f"EPSG:{crs_epsg}", "EPSG:4326", always_xy=True)

    with np.load(snap_dir / "graph.npz", allow_pickle=False) as d:
        indptr = d["indptr"]
        indices = d["indices"]
        eids = d["edge_id_of_csr_pos"]
        layer = d["layer"]
        len_m = d["len_m"]
        w_veh = d["w_vehicle"]
        node_xy = d["node_xy"]

    n_nodes = len(node_xy)
    lons, lats = transformer.transform(node_xy[:, 0], node_xy[:, 1])

    seen: set[tuple[int, int]] = set()
    arterials: list[list[float]] = []
    local: list[list[float]] = []

    # Speed >= ~10.5 m/s (~38 km/h) or long highway segments = arterial/collector
    for u in range(n_nodes):
        s0, s1 = int(indptr[u]), int(indptr[u + 1])
        for pos in range(s0, s1):
            eid = int(eids[pos])
            if int(layer[eid]) != 1:
                continue
            v = int(indices[pos])
            if v <= u:
                key = (v, u)
            else:
                key = (u, v)
            if key in seen:
                continue
            seen.add(key)

            length = float(len_m[eid])
            wt = float(w_veh[eid])
            if not np.isfinite(length) or length < 8.0 or not np.isfinite(wt) or wt <= 0.0:
                continue
            speed = length / wt
            seg = [
                round(float(lons[u]), 5),
                round(float(lats[u]), 5),
                round(float(lons[v]), 5),
                round(float(lats[v]), 5),
            ]
            if speed >= 10.5 or length >= 220.0:
                arterials.append(seg)
            else:
                local.append(seg)

    # Also build light ward centroids for subtle map labels (no geometry bloat).
    wards_path = snap_dir / "wards.geojson"
    wards_geo = (
        json.loads(wards_path.read_text(encoding="utf-8"))
        if wards_path.is_file()
        else {"type": "FeatureCollection", "features": []}
    )
    out = {
        "city_id": city_id,
        "arterials": arterials,
        "local": local,
        "wards": wards_geo,
    }
    out_path = snap_dir / "basemap_roads.json"
    out_path.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    size_mb = out_path.stat().st_size / (1024 * 1024)
    return {
        "city_id": city_id,
        "arterials": len(arterials),
        "local": len(local),
        "wards": len(wards_geo.get("features", [])),
        "size_mb": round(size_mb, 3),
        "path": str(out_path),
    }


def main() -> None:
    cities = sys.argv[1:] or ["pune", "surat"]
    for c in cities:
        if (SNAPSHOTS_DIR / c / "graph.npz").is_file():
            info = export_city_basemap(c)
            print(json.dumps(info))
        else:
            print(json.dumps({"city_id": c, "skipped": "no graph.npz"}))


if __name__ == "__main__":
    main()
