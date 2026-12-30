"""Tests for Slice 4: T13B flood-prone road risk fallback & T43 CSV situation report."""

from __future__ import annotations

import csv
import io

import numpy as np

from anvexa.api.main import create_app
from anvexa.flood.road_risk import score_flood_prone_roads_rule
from anvexa.graph.multimodal import EdgeFlag
from tests.test_api import _ASGIClient


def test_t13b_road_risk_bounds_monotonicity_and_dry_flyover() -> None:
    hand = np.array([0.0, 2.0, 8.0, 15.0, 1.0, 10.0], dtype=np.float32)
    flags = np.array(
        [
            0,
            0,
            0,
            0,
            int(EdgeFlag.DRY_FLYOVER),
            int(EdgeFlag.UNDERPASS),
        ],
        dtype=np.uint32,
    )
    slope = np.array([0.2, 2.0, 2.0, 5.0, 0.0, 3.0], dtype=np.float32)
    res = score_flood_prone_roads_rule(hand, flags, slope)
    assert res.method == "rule_fallback"
    assert res.scores.shape == (6,)
    assert np.all((res.scores >= 0.0) & (res.scores <= 1.0))
    # Monotone decreasing with higher HAND for plain roads
    assert res.scores[0] > res.scores[1] > res.scores[2] >= res.scores[3]
    # Dry flyover stays low risk despite low HAND
    assert res.scores[4] <= 0.10
    # Underpass is flagged high risk even at high HAND
    assert res.scores[5] >= 0.85
    assert res.high_risk_count >= 2


def test_t43_situation_report_csv() -> None:
    client = _ASGIClient(create_app())
    resp = client.get("/api/city/pune/report.csv?discharge_cusecs=40000&shuttle_k=2")
    assert resp.status_code == 200
    assert "text/csv" in resp.headers.get("content-type", "")
    rows = list(csv.reader(io.StringIO(resp.content.decode("utf-8"))))
    assert rows[0] == ["section", "key", "value", "extra"]
    sections = {r[0] for r in rows[1:]}
    assert {"meta", "kpi", "closures", "plan_A", "plan_B", "plan_C"}.issubset(sections)
