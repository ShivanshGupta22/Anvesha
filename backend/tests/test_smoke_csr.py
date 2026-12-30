"""T05: CSR smoke tests & RAM baseline (zero-weight trap vs np.inf blocking)."""

from __future__ import annotations

import numpy as np
import psutil
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

from anvexa import MIN_W


def test_zero_weight_is_not_blocking() -> None:
    """Trap T-1: setting a CSR data entry to 0.0 does NOT block the edge in SciPy."""
    data = np.array([1.0, 0.0, 5.0], dtype=np.float64)
    row = np.array([0, 0, 1], dtype=np.int32)
    col = np.array([1, 2, 2], dtype=np.int32)
    mat = sp.csr_matrix((data, (row, col)), shape=(3, 3))

    dist = dijkstra(mat, directed=True, indices=0)
    # 0.0 entry behaves as a zero-cost edge (teleport), NOT a blocked edge.
    assert dist[2] == 0.0


def test_inf_blocks_edge_and_min_only_three_tuple() -> None:
    """Masked edges with np.inf are blocked; min_only + return_predecessors returns 3-tuple."""
    data = np.array([10.0, np.inf, 5.0], dtype=np.float64)
    row = np.array([0, 0, 1], dtype=np.int32)
    col = np.array([1, 2, 2], dtype=np.int32)
    mat = sp.csr_matrix((data, (row, col)), shape=(3, 3))

    out = dijkstra(mat, directed=True, indices=[0], min_only=True, return_predecessors=True)
    assert len(out) == 3
    dist, pred, srcs = out
    assert np.isclose(dist[2], 15.0)
    assert pred[2] == 1
    assert srcs[2] == 0


def test_min_w_constant_positive() -> None:
    assert MIN_W == 0.001


def test_idle_rss_logged() -> None:
    rss_mb = psutil.Process().memory_info().rss / (1024 * 1024)
    print(f"T05_IDLE_RSS_MB={rss_mb:.2f}")
    assert rss_mb > 0
