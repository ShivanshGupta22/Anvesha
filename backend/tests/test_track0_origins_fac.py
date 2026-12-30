"""Unit & property tests for Track 0.4 (H3 res 9 aggregation) and Track 0.5 (all-three metrics)."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import numpy as np
import pytest
import rasterio
from hypothesis import given, settings
from hypothesis import strategies as st
from rasterio.transform import from_origin

from anvexa.ingest.demand_h3 import aggregate_worldpop_to_h3, check_population_conservation

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_audit_module():
    spec = importlib.util.spec_from_file_location(
        "audit_track0_origins_fac",
        REPO_ROOT / "backend" / "scripts" / "audit_track0_origins_fac.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_raster(path: Path, data: np.ndarray, lon0: float, lat_top: float, px: float) -> None:
    transform = from_origin(lon0, lat_top, px, px)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype=np.float32,
        crs="OGC:CRS84",
        transform=transform,
        nodata=-99999.0,
    ) as dst:
        dst.write(data.astype(np.float32), 1)


def test_demand_h3_conservation_and_res9_disaggregation(tmp_path: Path) -> None:
    px = 1.0 / 120.0  # 30 arc-sec (~1 km)
    arr = np.linspace(500.0, 4000.0, 36, dtype=np.float32).reshape(6, 6)
    arr[0, 0] = -99999.0  # nodata pixel must be excluded
    arr[1, 1] = 0.0  # zero pixel must be excluded
    tif = tmp_path / "pop_1km.tif"
    lon0, lat_top = 73.80, 18.55
    _write_raster(tif, arr, lon0=lon0, lat_top=lat_top, px=px)
    bbox = (lon0, lat_top - 6 * px, lon0 + 6 * px, lat_top)

    expected_sum = float(np.sum(arr[(arr > 0) & (arr != -99999.0)].astype(np.float64)))

    g8_c = aggregate_worldpop_to_h3(tif, bbox, resolution=8)  # default = centroid
    g9_c = aggregate_worldpop_to_h3(tif, bbox, resolution=9, method="centroid")
    g9_p1 = aggregate_worldpop_to_h3(tif, bbox, resolution=9, method="proportional")
    g9_p2 = aggregate_worldpop_to_h3(tif, bbox, resolution=9, method="proportional")

    for g in (g8_c, g9_c, g9_p1, g9_p2):
        total = float(g["population"].sum())
        rel_err = abs(total - expected_sum) / expected_sum
        assert rel_err <= 0.01
        assert rel_err < 1e-6
        assert (g["population"] > 0).all()
        assert np.all(np.isfinite(g["population"]))

    # Proportional res 9 populates many more cells than centroid res 8 or centroid res 9 on a 1 km raster.
    assert len(g9_p1) > len(g9_c)
    assert len(g9_p1) > len(g8_c)
    # Deterministic output
    assert g9_p1["hex_id"].tolist() == g9_p2["hex_id"].tolist()
    assert np.allclose(g9_p1["population"].to_numpy(), g9_p2["population"].to_numpy(), rtol=0.0, atol=1e-12)


def test_demand_h3_conservation_helper_and_validation(tmp_path: Path) -> None:
    assert check_population_conservation(1000.0, 1005.0, tol=0.01) < 0.01
    with pytest.raises(ValueError):
        check_population_conservation(1020.0, 1000.0, tol=0.01)
    with pytest.raises(ValueError):
        check_population_conservation(1.0, 0.0, tol=0.01)

    tif = tmp_path / "tiny.tif"
    _write_raster(tif, np.full((2, 2), 10.0, dtype=np.float32), 73.80, 18.52, 0.01)
    with pytest.raises(ValueError):
        aggregate_worldpop_to_h3(tif, (73.80, 18.50, 73.82, 18.52), method="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        aggregate_worldpop_to_h3(tif, (73.80, 18.50, 73.82, 18.52), resolution=16)


def test_demand_h3_real_worldpop_conservation_if_present() -> None:
    tif = REPO_ROOT / "data" / "raw" / "ind_ppp_2020_1km_Aggregated.tif"
    if not tif.exists():
        pytest.skip("Optional 1 km WorldPop raster not on disk")
    bbox = (73.73, 18.41, 73.99, 18.64)
    g8 = aggregate_worldpop_to_h3(tif, bbox, resolution=8, method="centroid", conservation_tol=0.01)
    g9 = aggregate_worldpop_to_h3(tif, bbox, resolution=9, method="proportional", conservation_tol=0.01)
    assert len(g8) == 848
    assert len(g9) >= 5000
    assert g8.attrs["conservation_rel_err"] <= 0.01
    assert g9.attrs["conservation_rel_err"] <= 0.01
    assert float(g9["population"].sum()) == pytest.approx(float(g8["population"].sum()), rel=1e-6)


def test_demand_h3_no_hardcoded_city_or_epsg() -> None:
    text = (REPO_ROOT / "backend" / "src" / "anvexa" / "ingest" / "demand_h3.py").read_text(encoding="utf-8")
    assert re.search(r"\b(pune|bhide|swargate|surat)\b", text, re.IGNORECASE) is None
    assert re.search(r"EPSG:\d+", text) is None


def test_all_three_hand_checked_and_edge_cases() -> None:
    mod = _load_audit_module()
    pop = np.array([100.0, 200.0, 300.0, 400.0], dtype=np.float64)
    limits = {"hospital": 1800.0, "school": 1500.0, "market": 1800.0}

    # Hex 0 (100): reaches all 3 at base, loses school at scenario
    # Hex 1 (200): reaches all 3 at base and scenario
    # Hex 2 (300): reaches hospital + market only (never school)
    # Hex 3 (400): reaches none
    base = {
        "hospital": np.array([600.0, 700.0, 800.0, 2500.0]),
        "school": np.array([600.0, 700.0, 2000.0, 2500.0]),
        "market": np.array([600.0, 700.0, 800.0, 2500.0]),
    }
    scen = {
        "hospital": np.array([600.0, 700.0, 800.0, 2500.0]),
        "school": np.array([1600.0, 700.0, 2000.0, 2500.0]),
        "market": np.array([600.0, 700.0, 800.0, 2500.0]),
    }
    out = mod.compute_all_three_metrics(base, scen, pop, limits)
    # Total=1000; base all-three=300 (30%); scen all-three=200 (20%); cut=100
    assert out["base_connected_pct"] == pytest.approx(30.0)
    assert out["scen_connected_pct"] == pytest.approx(20.0)
    assert out["loss_pp"] == pytest.approx(10.0)
    assert out["share_of_base_connected_pct"] == pytest.approx(100.0 / 300.0 * 100.0)
    assert out["all_three_base_le_min_type"] is True
    assert out["all_three_scen_le_min_type"] is True

    # Zero baseline connected -> no division by zero
    inf_arr = np.full(4, np.inf)
    zero_out = mod.compute_all_three_metrics(
        {"hospital": inf_arr, "school": inf_arr, "market": inf_arr},
        {"hospital": inf_arr, "school": inf_arr, "market": inf_arr},
        pop,
        limits,
    )
    assert zero_out["base_connected_pct"] == 0.0
    assert zero_out["loss_pp"] == 0.0
    assert zero_out["share_of_base_connected_pct"] == 0.0

    # No disruption -> 0 loss
    same_out = mod.compute_all_three_metrics(base, base, pop, limits)
    assert same_out["loss_pp"] == pytest.approx(0.0)
    assert same_out["share_of_base_connected_pct"] == pytest.approx(0.0)


@settings(max_examples=60, deadline=None)
@given(
    n=st.integers(min_value=1, max_value=40),
    data=st.data(),
)
def test_all_three_hypothesis_le_min_per_type(n: int, data: st.DataObject) -> None:
    mod = _load_audit_module()
    pop = np.asarray(
        data.draw(st.lists(st.floats(min_value=0.0, max_value=5000.0, allow_nan=False, allow_infinity=False), min_size=n, max_size=n)),
        dtype=np.float64,
    )
    limits = {"hospital": 1800.0, "school": 1500.0, "market": 1800.0}
    base = {}
    scen = {}
    for ft in ("hospital", "school", "market"):
        b = np.asarray(
            data.draw(st.lists(st.floats(min_value=1.0, max_value=4000.0, allow_nan=False, allow_infinity=False), min_size=n, max_size=n)),
            dtype=np.float64,
        )
        delta = np.asarray(
            data.draw(st.lists(st.floats(min_value=0.0, max_value=4000.0, allow_nan=False, allow_infinity=False), min_size=n, max_size=n)),
            dtype=np.float64,
        )
        base[ft] = b
        scen[ft] = b + delta  # monotone disruption

    out = mod.compute_all_three_metrics(base, scen, pop, limits)
    assert out["all_three_base_le_min_type"] is True
    assert out["all_three_scen_le_min_type"] is True
    assert out["loss_pp"] >= -1e-9
    assert out["share_of_base_connected_pct"] >= -1e-9
    assert out["share_of_base_connected_pct"] <= 100.0 + 1e-9
