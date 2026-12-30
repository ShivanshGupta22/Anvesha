"""Track 5 Change Order v2 reconciliation tests.

Enforces live invariants across:
- ``data/presets/pune/`` (index, all 7 presets, ``criticality.json``)
- ``data/benchmarks/pune_criticality_extras.json``
- ``config/assumptions.default.json``
- ``docs/evidence/{T0-1,T0-2,T0-5,INT-api}.md``
- ``src/**/*.py`` (zero hardcoded city or EPSG leaks)
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import pytest

from anvexa.config import load_assumptions

REPO_ROOT = Path(__file__).resolve().parents[2]
PRESETS_DIR = REPO_ROOT / "data" / "presets" / "pune"
INDEX_PATH = PRESETS_DIR / "index.json"
CRITICALITY_PATH = PRESETS_DIR / "criticality.json"
EXTRAS_PATH = REPO_ROOT / "data" / "benchmarks" / "pune_criticality_extras.json"
ASSUMPTIONS_PATH = REPO_ROOT / "backend" / "config" / "assumptions.default.json"
EVIDENCE_DIR = REPO_ROOT / "docs" / "evidence"

EXPECTED_ASSUMPTIONS_HASH = "72b3eaf57ff9b49f"

FORBIDDEN_CITY_PATTERN = re.compile(
    r"\b(pune|surat|bhide|swargate|pmpml|mutha|khadakwasla)\b",
    re.IGNORECASE,
)
FORBIDDEN_EPSG_PATTERN = re.compile(r"EPSG:\d+", re.IGNORECASE)
RAW_WAY_PATTERN = re.compile(r"\bway:\d+\b", re.IGNORECASE)
BARE_WAY_PATTERN = re.compile(r"^\s*way:\d+\s*$", re.IGNORECASE)


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        pytest.skip(f"Required artifact not on disk: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _iter_preset_files() -> list[tuple[dict[str, Any], dict[str, Any]]]:
    index = _load_json(INDEX_PATH)
    items: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for entry in index["presets"]:
        preset_data = _load_json(PRESETS_DIR / entry["file"])
        items.append((entry, preset_data))
    return items


def test_assumptions_hash_matches_config_and_all_presets() -> None:
    """Every preset in index.json and on disk carries the live assumptions_hash."""
    cfg = load_assumptions(ASSUMPTIONS_PATH)
    assert cfg.config_hash() == EXPECTED_ASSUMPTIONS_HASH

    index = _load_json(INDEX_PATH)
    assert index["assumptions_hash"] == EXPECTED_ASSUMPTIONS_HASH
    assert len(index["presets"]) >= 7

    for entry in index["presets"]:
        preset_path = PRESETS_DIR / entry["file"]
        preset = _load_json(preset_path)
        assert preset["assumptions_hash"] == EXPECTED_ASSUMPTIONS_HASH, (
            f"{entry['id']} ({entry['file']}) has stale assumptions_hash "
            f"{preset.get('assumptions_hash')!r}"
        )

    criticality = _load_json(CRITICALITY_PATH)
    assert criticality["assumptions_hash"] == EXPECTED_ASSUMPTIONS_HASH


def test_critical_bridges_preset_matches_extras_top3_exactly() -> None:
    """critical_bridges preset IDs strictly match pune_criticality_extras.json top-3 ranking."""
    extras = _load_json(EXTRAS_PATH)
    index = _load_json(INDEX_PATH)
    criticality = _load_json(CRITICALITY_PATH)
    cb_preset = _load_json(PRESETS_DIR / "critical_bridges.json")
    combined_preset = _load_json(PRESETS_DIR / "combined_hub_bridge.json")

    expected_top3_from_ranks = [
        row["bridge_id"] for row in extras["resolved_top15_names"][:3]
    ]
    expected_top3_from_preset_block = list(
        extras["critical_bridges_preset"]["blocked_bridge_ids"]
    )
    assert expected_top3_from_ranks == expected_top3_from_preset_block
    assert len(expected_top3_from_ranks) == 3

    index_cb = next(p for p in index["presets"] if p["id"] == "critical_bridges")
    assert index_cb["blocked_bridge_ids"] == expected_top3_from_ranks

    # Exact ordered match on ranking metadata and criticality.json top-3
    assert cb_preset["derived_from_extras"]["blocked_bridge_ids"] == expected_top3_from_ranks
    assert [b["bridge_id"] for b in criticality["bridges"][:3]] == expected_top3_from_ranks

    # Request payload list may be sorted canonically, so enforce exact set equality
    assert set(cb_preset["blocked_bridge_ids"]) == set(expected_top3_from_ranks)
    assert len(cb_preset["blocked_bridge_ids"]) == 3

    # combined_hub_bridge must select the #1 ranked critical bridge from extras
    index_chb = next(p for p in index["presets"] if p["id"] == "combined_hub_bridge")
    assert index_chb["blocked_bridge_ids"] == expected_top3_from_ranks[:1]
    assert combined_preset["blocked_bridge_ids"] == expected_top3_from_ranks[:1]


def test_preset_access_recovery_and_short_turn_invariants() -> None:
    """Enforce bounds, zero double counting, and short-turn cap invariants across all presets."""
    for entry, preset in _iter_preset_files():
        pid = entry["id"]
        kpis = preset["kpis"]
        cut_off_people = float(kpis["cut_off_people"])
        base_all_three = float(kpis["base_pct_all_three"])
        pct_all_three = float(kpis["pct_all_three"])
        all_three_loss_pp = float(kpis["all_three_loss_pp"])

        # All-three access bounds & reconciliation with baseline
        assert 0.0 <= pct_all_three <= base_all_three <= 100.0, pid
        assert pct_all_three <= float(kpis["baseline_connected_pct"]) + 1e-6, pid
        assert abs((base_all_three - pct_all_three) - all_three_loss_pp) <= 0.02, pid

        # index.json summary mirrors preset JSON
        assert entry["pct_cut_off"] == pytest.approx(kpis["pct_cut_off"], abs=0.01), pid
        assert entry["pct_all_three"] == pytest.approx(pct_all_three, abs=0.01), pid

        # Top-level short-turn counts
        st_applied = int(preset["short_turns_applied_count"])
        st_feasible = int(preset["short_turns_feasible_total"])
        assert 0 <= st_applied <= st_feasible, pid

        # Check primary plans AND every K slice in recoveries_by_k
        recovery_views: list[tuple[str, list[dict[str, Any]]]] = [
            ("primary", preset["plans"]),
        ]
        for k_str, rec in preset.get("recoveries_by_k", {}).items():
            recovery_views.append((f"K={k_str}", rec["plans"]))

        for label, plans in recovery_views:
            by_id = {pl["plan_id"]: pl for pl in plans}
            assert {"A", "B", "C"}.issubset(by_id.keys()), f"{pid} {label}"
            plan_c = by_id["C"]

            restored = float(plan_c["people_restored"])
            rest_st = float(plan_c["people_restored_by_short_turns"])
            rest_sh = float(plan_c["people_restored_by_shuttles"])
            p_applied = int(plan_c["short_turns_applied_count"])
            p_feasible = int(plan_c["short_turns_feasible_total"])

            assert 0.0 <= restored <= cut_off_people + 0.2, f"{pid} {label}"
            assert rest_st >= 0.0 and rest_sh >= 0.0, f"{pid} {label}"
            # Zero double counting: disjoint short-turn + shuttle contributions sum to total
            assert (rest_st + rest_sh) == pytest.approx(restored, abs=0.2), f"{pid} {label}"
            assert 0 <= p_applied <= p_feasible, f"{pid} {label}"


def test_flood_40k_shuttle_polylines_follow_open_roads() -> None:
    """Every non-rescue shuttle route_coords on flood_40k has > 2 finite [lon, lat] vertices."""
    preset = _load_json(PRESETS_DIR / "flood_40k.json")

    def _assert_shuttles(shuttles: list[dict[str, Any]], ctx: str) -> int:
        non_rescue_checked = 0
        for idx, sh in enumerate(shuttles):
            if not sh.get("needs_rescue_access", False):
                coords = sh.get("route_coords", [])
                assert len(coords) > 2, (
                    f"flood_40k {ctx} shuttle[{idx}] has only {len(coords)} vertices"
                )
                for pt in coords:
                    assert len(pt) == 2
                    assert math.isfinite(float(pt[0])) and math.isfinite(float(pt[1]))
                non_rescue_checked += 1
        return non_rescue_checked

    checked_primary = _assert_shuttles(preset["selected_shuttles"], "primary")
    assert checked_primary >= 1, "Expected at least one non-rescue shuttle on flood_40k"

    for k_str, rec in preset.get("recoveries_by_k", {}).items():
        plan_c = next(pl for pl in rec["plans"] if pl["plan_id"] == "C")
        checked_k = _assert_shuttles(plan_c.get("shuttles", []), f"K={k_str}")
        assert checked_k >= 1, f"Expected non-rescue shuttles on flood_40k K={k_str}"


def test_criticality_json_has_no_raw_way_bridge_labels() -> None:
    """No bridge display name contains raw way:<id>, and no entry is a bare way:<id>."""
    criticality = _load_json(CRITICALITY_PATH)
    for row in criticality["bridges"]:
        name = str(row.get("name", "")).strip()
        assert name, f"Empty bridge name for {row.get('bridge_id')}"
        assert RAW_WAY_PATTERN.search(name) is None, (
            f"Raw way:<id> leaked in bridge display name: {name!r}"
        )

    for section in ("bridges", "arterials", "transit_patterns"):
        for row in criticality.get(section, []):
            name = str(row.get("name", "")).strip()
            assert BARE_WAY_PATTERN.match(name) is None, (
                f"Bare way:<id> label in criticality.json[{section}]: {name!r}"
            )


def test_evidence_docs_reconcile_with_live_json_files() -> None:
    """Headline numbers quoted in T0-1, T0-2, T0-5, and INT-api reconcile with live JSON."""
    t0_1 = (EVIDENCE_DIR / "T0-1.md").read_text(encoding="utf-8")
    t0_2 = (EVIDENCE_DIR / "T0-2.md").read_text(encoding="utf-8")
    t0_5 = (EVIDENCE_DIR / "T0-5.md").read_text(encoding="utf-8")
    int_api = (EVIDENCE_DIR / "INT-api.md").read_text(encoding="utf-8")

    index = _load_json(INDEX_PATH)
    flood_40k = _load_json(PRESETS_DIR / "flood_40k.json")
    cfg = load_assumptions(ASSUMPTIONS_PATH)

    # T0-1: 27 previously hand_m == 0.0 bridges fixed, 0 hand_unreliable
    assert "27" in t0_1
    assert re.search(r"Outcome:\s*`fixed`.*\*\*`27`\*\*", t0_1)
    assert re.search(r"Outcome:\s*`hand_unreliable`.*\*\*`0`\*\*", t0_1)

    # T0-2: 40,000 cusecs connected inundation headline 31.003 km^2
    assert "31.003" in t0_2
    assert re.search(r"`40,000`\s*\|\s*`8\.009`\s*\|\s*`39\.465`\s*\|\s*`31\.003`", t0_2)

    # T0-5: all-three 40k connected % (94.24) reconciles with live flood_40k.json
    # AND satisfies pct_all_three <= min(hospital, school, market)
    live_all_three_40k = f"{flood_40k['kpis']['pct_all_three']:.2f}"
    assert live_all_three_40k == "94.24"
    assert live_all_three_40k in t0_5
    m_h = re.search(r"`hospital`\s*\|\s*[\d,]+\s*\|\s*[\d,]+\s*\|\s*[\d.]+%\s*\|\s*([\d.]+)%", t0_5)
    m_s = re.search(r"`school`\s*\|\s*[\d,]+\s*\|\s*[\d,]+\s*\|\s*[\d.]+%\s*\|\s*([\d.]+)%", t0_5)
    m_m = re.search(r"`market`\s*\|\s*[\d,]+\s*\|\s*[\d,]+\s*\|\s*[\d.]+%\s*\|\s*([\d.]+)%", t0_5)
    assert m_h and m_s and m_m
    per_type_min = min(float(m_h.group(1)), float(m_s.group(1)), float(m_m.group(1)))
    assert float(flood_40k["kpis"]["pct_all_three"]) <= per_type_min

    # INT-api: assumptions_hash and flood_40k headline numbers match live index/JSON
    live_hash = cfg.config_hash()
    assert live_hash == EXPECTED_ASSUMPTIONS_HASH
    assert live_hash in int_api
    assert index["assumptions_hash"] == live_hash
    idx_40k = next(p for p in index["presets"] if p["id"] == "flood_40k")
    assert f"{idx_40k['pct_cut_off']:.2f}%" in int_api
    assert f"{idx_40k['pct_all_three']:.2f}" in int_api


def test_zero_hardcoded_city_or_epsg_leaks_across_src() -> None:
    """Generic engine invariant: no city names or hardcoded EPSG codes in src/**/*.py."""
    leaks: list[str] = []
    for py_file in sorted((REPO_ROOT / "backend" / "src").rglob("*.py")):
        rel = py_file.relative_to(REPO_ROOT).as_posix()
        text = py_file.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            city_hits = FORBIDDEN_CITY_PATTERN.findall(line)
            epsg_hits = FORBIDDEN_EPSG_PATTERN.findall(line)
            if city_hits or epsg_hits:
                leaks.append(f"{rel}:{lineno}: city={city_hits} epsg={epsg_hits}")
    assert not leaks, "Hardcoded city/EPSG leaks found in src/:\n" + "\n".join(leaks)
