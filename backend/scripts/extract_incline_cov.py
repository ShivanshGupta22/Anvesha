"""Stream OSM PBF over a city bbox to measure exact ``incline`` tag coverage.

Updates ``<snapshot>/tag_coverage.json`` strictly additively — all existing keys
and values are preserved untouched, and ``incline`` is added under ``tag_counts``
and ``tag_fraction`` (plus ``incline_details`` summary if helpful, or kept clean
under ``tag_counts``/``tag_fraction`` and optional ``incline_summary``).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import osmium

from anvexa.ingest.osm_extract import HIGHWAY_WALKABLE, _in_bbox

logger = logging.getLogger(__name__)

DEFAULT_PBF = Path("data/raw/western-zone-latest.osm.pbf")
DEFAULT_TAG_COV = Path("data/snapshots/pune/tag_coverage.json")
DEFAULT_BBOX = (73.73, 18.41, 73.99, 18.64)  # Pune full bbox (lon_min, lat_min, lon_max, lat_max)


class _InclineCoverageHandler(osmium.SimpleHandler):
    """Stream highways inside bbox using the exact same inclusion rule as osm_extract.py."""

    def __init__(self, bbox: tuple[float, float, float, float]) -> None:
        super().__init__()
        self.bbox = bbox
        self.highway_total = 0
        self.incline_count = 0
        self.incline_on_bridge_or_tunnel = 0
        self.incline_values: Counter[str] = Counter()
        self.incline_by_way: dict[int, str] = {}

    def way(self, w: osmium.osm.Way) -> None:
        hw = w.tags.get("highway")
        if hw not in HIGHWAY_WALKABLE:
            return

        any_inside = False
        n_valid = 0
        for nd in w.nodes:
            if not nd.location.valid():
                continue
            n_valid += 1
            if _in_bbox(nd.location.lon, nd.location.lat, self.bbox):
                any_inside = True
        if not any_inside or n_valid < 2:
            return

        self.highway_total += 1
        inc = w.tags.get("incline")
        if inc is not None:
            inc_s = str(inc).strip()
            self.incline_count += 1
            self.incline_values[inc_s] += 1
            self.incline_by_way[int(w.id)] = inc_s
            is_bridge = str(w.tags.get("bridge", "")).strip().lower() not in {"", "no", "false", "0"}
            is_tunnel = str(w.tags.get("tunnel", "")).strip().lower() not in {"", "no", "false", "0"}
            if is_bridge or is_tunnel:
                self.incline_on_bridge_or_tunnel += 1


def extract_incline_coverage(
    pbf_path: Path,
    bbox: tuple[float, float, float, float],
    tag_coverage_path: Path | None = None,
    *,
    allow_denom_mismatch: bool = False,
) -> dict[str, Any]:
    """Compute exact ``incline`` tag count and fraction over ``bbox``."""
    handler = _InclineCoverageHandler(bbox)
    handler.apply_file(str(pbf_path), locations=True)

    total = handler.highway_total
    count = handler.incline_count
    fraction = round(count / total, 6) if total > 0 else 0.0
    fraction_4dp = round(count / total, 4) if total > 0 else 0.0

    result: dict[str, Any] = {
        "pbf": str(pbf_path).replace("\\", "/"),
        "bbox": list(bbox),
        "highway_ways": total,
        "incline_count": count,
        "incline_fraction": fraction,
        "incline_fraction_4dp": fraction_4dp,
        "incline_on_bridge_or_tunnel": handler.incline_on_bridge_or_tunnel,
        "top_values": dict(handler.incline_values.most_common(15)),
        "incline_by_way": {str(k): v for k, v in sorted(handler.incline_by_way.items())},
    }

    if tag_coverage_path is not None:
        existing: dict[str, Any] = json.loads(tag_coverage_path.read_text(encoding="utf-8"))
        # Preserve every existing key/value untouched; only add/update `incline`.
        tag_counts = dict(existing.get("tag_counts", {}))
        tag_fraction = dict(existing.get("tag_fraction", {}))
        existing_denom = int(existing.get("highway_ways") or total)
        if existing_denom != total:
            msg = (
                f"Denominator mismatch for {tag_coverage_path}: "
                f"existing highway_ways={existing_denom} != PBF highway_ways={total}"
            )
            if not allow_denom_mismatch:
                raise ValueError(f"{msg}. Pass --allow-denom-mismatch to override.")
            logger.warning("%s (continuing due to allow_denom_mismatch=True)", msg)
        frac_for_file = round(count / existing_denom, 6) if existing_denom > 0 else 0.0
        tag_counts["incline"] = int(count)
        tag_fraction["incline"] = frac_for_file
        existing["tag_counts"] = dict(sorted(tag_counts.items()))
        existing["tag_fraction"] = dict(sorted(tag_fraction.items()))
        out_text = json.dumps(existing, indent=2, sort_keys=True) + "\n"
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=tag_coverage_path.parent,
                suffix=".tmp",
                delete=False,
            ) as tmp_fh:
                tmp_path = tmp_fh.name
                tmp_fh.write(out_text)
                tmp_fh.flush()
                os.fsync(tmp_fh.fileno())
            os.replace(tmp_path, tag_coverage_path)
            tmp_path = None
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract OSM incline tag coverage for a bbox.")
    parser.add_argument("--pbf", type=Path, default=DEFAULT_PBF)
    parser.add_argument("--tag-coverage", type=Path, default=DEFAULT_TAG_COV)
    parser.add_argument(
        "--bbox",
        type=float,
        nargs=4,
        default=list(DEFAULT_BBOX),
        metavar=("LON_MIN", "LAT_MIN", "LON_MAX", "LAT_MAX"),
    )
    parser.add_argument("--no-write", action="store_true")
    parser.add_argument(
        "--allow-denom-mismatch",
        action="store_true",
        help="Warn instead of failing if tag_coverage.json highway_ways differs from PBF count.",
    )
    args = parser.parse_args()

    bbox = (float(args.bbox[0]), float(args.bbox[1]), float(args.bbox[2]), float(args.bbox[3]))
    res = extract_incline_coverage(
        args.pbf,
        bbox,
        tag_coverage_path=None if args.no_write else args.tag_coverage,
        allow_denom_mismatch=args.allow_denom_mismatch,
    )
    printable = {k: v for k, v in res.items() if k != "incline_by_way"}
    print(json.dumps(printable, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
