"""Track 1 unit & invariant tests: Kendall tau-b, exceedance prob, bridge name resolver,
data-driven preset generator, zero city/EPSG leaks, and Pune benchmark sanity.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import kendalltau

from anvexa.metrics.criticality import (
    CriticalityRow,
    build_critical_bridge_preset,
    compute_exceedance_probability,
    compute_kendall_tau_b_with_ci,
    resolve_bridge_display_name,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_kendall_tau_b_handles_ties_and_matches_scipy() -> None:
    x = np.array([10.0, 0.0, 0.0, 0.0, 5.0, 0.0, 2.0, 0.0, 10.0, 1.0, 0.0, 3.0])
    y = np.array([9.0, 1.0, 1.0, 2.0, 8.0, 1.0, 4.0, 0.0, 7.0, 3.0, 1.0, 5.0])
    expected = kendalltau(x, y, variant="b")

    res = compute_kendall_tau_b_with_ci(x, y, seed=20270101, n_boot=2000)
    assert res["tau"] == pytest.approx(float(expected.statistic), abs=1e-12)
    assert res["p"] == pytest.approx(float(expected.pvalue), abs=1e-12)
    assert res["n_bridges"] == len(x)
    assert res["n_boot"] == 2000
    assert res["seed"] == 20270101
    assert res["degenerate"] is False
    assert -1.0 <= res["ci_95_low"] <= res["tau"] <= res["ci_95_high"] <= 1.0
    assert "centrality alone can mislead" in res["note"]


def test_kendall_tau_b_deterministic_bootstrap_seed() -> None:
    rng = np.random.default_rng(99)
    x = rng.normal(size=40)
    y = 0.3 * x + rng.normal(scale=1.2, size=40)

    r1 = compute_kendall_tau_b_with_ci(x, y, seed=20270101, n_boot=2000)
    r2 = compute_kendall_tau_b_with_ci(x, y, seed=20270101, n_boot=2000)
    assert r1 == r2

    r_other = compute_kendall_tau_b_with_ci(x, y, seed=123456, n_boot=2000)
    assert r_other["tau"] == pytest.approx(r1["tau"], abs=1e-12)
    assert (r_other["ci_95_low"], r_other["ci_95_high"]) != (r1["ci_95_low"], r1["ci_95_high"])


def test_kendall_tau_b_constant_short_and_nonfinite_arrays() -> None:
    const = compute_kendall_tau_b_with_ci([1.0, 1.0, 1.0, 1.0], [1.0, 2.0, 3.0, 4.0], seed=20270101, n_boot=200)
    assert const["degenerate"] is True
    assert const["tau"] == 0.0
    assert const["p"] == 1.0
    assert const["ci_95_low"] == 0.0
    assert const["ci_95_high"] == 0.0
    assert const["n_bridges"] == 4

    short = compute_kendall_tau_b_with_ci([5.0], [9.0], seed=20270101, n_boot=200)
    assert short["degenerate"] is True
    assert short["n_bridges"] == 1

    with_nan = compute_kendall_tau_b_with_ci([1.0, np.nan, 2.0, 3.0, 4.0], [1.0, 9.0, 2.0, 3.0, 4.0], n_boot=200)
    assert with_nan["n_bridges"] == 4
    assert with_nan["tau"] == pytest.approx(1.0)

    with pytest.raises(ValueError, match="same length"):
        compute_kendall_tau_b_with_ci([1.0, 2.0], [1.0])


def test_compute_exceedance_probability_boundary_and_empty() -> None:
    samples = np.array([0.0, 9999.9, 10000.0, 15000.0, np.nan])
    assert compute_exceedance_probability(samples, threshold=10000.0) == pytest.approx(0.5)
    assert compute_exceedance_probability([], threshold=10000.0) == 0.0
    assert compute_exceedance_probability([np.nan, np.inf], threshold=10000.0) == 0.0
    assert compute_exceedance_probability([0.0, 100.0, 5000.0], threshold=10000.0) == 0.0


def test_resolve_bridge_display_name_fallback_chain() -> None:
    # 1. Valid OSM name wins over road and ward.
    assert resolve_bridge_display_name("Riverfront Span", "Main Avenue", "Ward 4") == "Riverfront Span"
    # 2. Empty or raw way:<id> falls back to nearest named road.
    assert resolve_bridge_display_name("", "Main Avenue", "Ward 4") == "Main Avenue"
    assert resolve_bridge_display_name("way:860674984", "West Ring Road", "Ward 4") == "West Ring Road"
    assert resolve_bridge_display_name(" WAY: 12345 ", "East Link", "Ward 9") == "East Link"
    assert resolve_bridge_display_name(None, "Harbor Street", "Ward 1") == "Harbor Street"
    # 3. Raw/empty road also falls back to "unnamed bridge near <ward_or_area>".
    assert resolve_bridge_display_name("way:860674984", "way:111", "West Zone") == "unnamed bridge near West Zone"
    assert resolve_bridge_display_name("", "  ", "North Sector") == "unnamed bridge near North Sector"
    assert resolve_bridge_display_name("unnamed", None, "Old Quarter") == "unnamed bridge near Old Quarter"
    # 4. Never returns raw way:<id> even when everything is missing.
    fallback = resolve_bridge_display_name("way:999", "way:888", None)
    assert fallback == "unnamed bridge near unknown area"
    assert not re.match(r"^\s*way:\d+\s*$", fallback, re.IGNORECASE)


def test_build_critical_bridge_preset_matches_top_k_rows_and_dicts() -> None:
    rows = [
        CriticalityRow("g:b", "Bridge B", [10, 11], people_cut_off=500.0, pct_cut_off=0.01, fixed_cohort_delta_s=2.0, reachable_only_mean_s=600.0),
        CriticalityRow("g:a", "Bridge A", [1, 2], people_cut_off=2500.0, pct_cut_off=0.05, fixed_cohort_delta_s=5.0, reachable_only_mean_s=610.0),
        CriticalityRow("g:d", "Bridge D", [2, 3], people_cut_off=100.0, pct_cut_off=0.002, fixed_cohort_delta_s=1.0, reachable_only_mean_s=590.0),
        CriticalityRow("g:c", "Bridge C", [4], people_cut_off=500.0, pct_cut_off=0.01, fixed_cohort_delta_s=8.0, reachable_only_mean_s=620.0),
    ]
    preset = build_critical_bridge_preset(rows, k=3)
    assert preset["preset_id"] == "critical_bridges"
    assert preset["generated_from"] == "criticality_ranking"
    assert preset["k"] == 3
    assert preset["blocked_bridge_ids"] == ["g:a", "g:c", "g:b"]
    assert preset["blocked_edge_ids"] == [1, 2, 4, 10, 11]
    assert [b["rank"] for b in preset["bridges"]] == [1, 2, 3]
    assert [b["bridge_id"] for b in preset["bridges"]] == ["g:a", "g:c", "g:b"]

    # Explicit rank field in ranking-file dicts overrides raw ordering.
    ranked_dicts = [
        {"rank": 3, "bridge_id": "id:3", "name": "Third", "people_affected": 10.0, "cut_off_pct_if_closed": 0.1, "mean_delta_s": 0.5, "edge_ids": [9]},
        {"rank": 1, "bridge_id": "id:1", "name": "First", "people_affected": 100.0, "cut_off_pct_if_closed": 1.0, "mean_delta_s": 2.0, "edge_ids": [7, 8]},
        {"rank": 2, "bridge_id": "id:2", "name": "Second", "people_affected": 50.0, "cut_off_pct_if_closed": 0.5, "mean_delta_s": 1.0, "edge_ids": [8, 10]},
    ]
    preset2 = build_critical_bridge_preset(ranked_dicts, k=2)
    assert preset2["blocked_bridge_ids"] == ["id:1", "id:2"]
    assert preset2["blocked_edge_ids"] == [7, 8, 10]
    assert [b["name"] for b in preset2["bridges"]] == ["First", "Second"]

    # k=0 returns empty preset; negative k raises ValueError.
    empty = build_critical_bridge_preset(rows, k=0)
    assert empty["blocked_bridge_ids"] == []
    assert empty["blocked_edge_ids"] == []
    with pytest.raises(ValueError, match=">= 0"):
        build_critical_bridge_preset(rows, k=-1)


def test_criticality_module_has_zero_city_or_epsg_leaks() -> None:
    text = (REPO_ROOT / "backend" / "src" / "anvexa" / "metrics" / "criticality.py").read_text(encoding="utf-8")
    forbidden_patterns = [
        r"\bpune\b",
        r"\bsurat\b",
        r"\bbhide\b",
        r"\bswargate\b",
        r"\bpaud\b",
        r"\bmutha\b",
        r"\bmula\b",
        r"\baga\s+khan\b",
        r"\bharris\s+bridge\b",
        r"\bsangamwadi\b",
        r"EPSG:\d+",
    ]
    for pat in forbidden_patterns:
        hits = re.findall(pat, text, flags=re.IGNORECASE)
        assert not hits, f"Forbidden city/EPSG leak {pat!r} found in criticality.py: {hits}"


def test_pune_criticality_extras_benchmark_schema_and_invariants() -> None:
    path = REPO_ROOT / "data" / "benchmarks" / "pune_criticality_extras.json"
    if not path.is_file():
        pytest.skip("Benchmark artifact not generated yet")
    data = json.loads(path.read_text(encoding="utf-8"))
    kt = data["kendall_tau_b"]
    assert kt["n_bridges"] == 241
    assert kt["n_boot"] == 2000
    assert kt["seed"] == 20270101
    assert -1.0 <= kt["ci_95_low"] <= kt["tau"] <= kt["ci_95_high"] <= 1.0
    assert 0.0 <= kt["p"] <= 1.0

    p10k = data["p_cutoff_ge_10000"]
    assert 0.0 <= p10k <= 1.0
    assert data["monte_carlo"]["p_cutoff_ge_10000"] == p10k
    assert data["monte_carlo"]["n_samples"] == 200
    assert data["monte_carlo"]["seed"] == 20270101

    assert data["robust_network_summary"]["n_river_bridges"] == 241
    top15 = data["resolved_top15_names"]
    assert len(top15) == 15
    for row in top15:
        assert row["name"].strip()
        assert not re.match(r"^\s*way:\d+\s*$", row["name"], re.IGNORECASE), (
            f"Raw way:<id> leaked into display name: {row}"
        )

    preset = data["critical_bridges_preset"]
    assert preset["blocked_bridge_ids"] == [r["bridge_id"] for r in top15[:3]]
