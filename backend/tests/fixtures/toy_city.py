"""Part G: Hand-checked Toy City fixture for graph, KPI survivorship-bias, and CELF tests."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

TOY_HOSPITAL_NODE = 5
TOY_HOSPITAL_LIMIT_S = 1800.0

# Undirected edges: (u, v, weight_s, name)
TOY_EDGES: list[tuple[int, int, float, str]] = [
    (0, 1, 600.0, "e_0_1"),
    (1, 2, 600.0, "e_1_2"),
    (2, 5, 600.0, "Bridge X"),
    (1, 3, 900.0, "e_1_3"),
    (3, 4, 900.0, "e_3_4"),
    (4, 5, 900.0, "Bridge Y"),
]

# Hex populations at nodes (total 500)
TOY_HEX_POP: dict[int, float] = {
    0: 300.0,
    2: 100.0,
    3: 50.0,
    4: 50.0,
}

# Hand-checked expected outputs
EXPECTED_BASELINE_TIMES = {0: 1800.0, 2: 600.0, 3: 1800.0, 4: 900.0}
EXPECTED_BLOCK_X_TIMES = {0: 3300.0, 2: 3300.0, 3: 1800.0, 4: 900.0}
EXPECTED_BASELINE_MEAN_S = 1470.0
EXPECTED_BLOCK_X_CUT_OFF_PCT = 0.80
EXPECTED_BLOCK_X_REACHABLE_MEAN_S = 1350.0
EXPECTED_BLOCK_X_FIXED_COHORT_DELTA_S = 0.0

# CELF toy: four hexes h1..h4 pop 10 each; K=2 picks c1 then c3 -> total 40
CELF_TOY_POP = np.array([10.0, 10.0, 10.0, 10.0], dtype=np.float64)
CELF_TOY_COVERAGE = np.array(
    [
        [True, False, False],   # h1: c1
        [True, True, False],    # h2: c1, c2
        [False, True, True],    # h3: c2, c3
        [False, False, True],   # h4: c3
    ],
    dtype=bool,
)  # shape (4 hexes, 3 candidates)
CELF_TOY_K = 2
CELF_TOY_EXPECTED_INDICES = [0, 2]
CELF_TOY_EXPECTED_GAIN = 40.0


def build_toy_csr() -> tuple[sp.csr_matrix, dict[str, list[int]]]:
    """Return forward CSR (float64 seconds) and edge-position lookup by edge name."""
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    names: list[str] = []
    for u, v, w, name in TOY_EDGES:
        rows.extend([u, v])
        cols.extend([v, u])
        data.extend([w, w])
        names.extend([name, name])
    mat = sp.csr_matrix(
        (np.array(data, dtype=np.float64), (np.array(rows, dtype=np.int32), np.array(cols, dtype=np.int32))),
        shape=(6, 6),
    )
    # Map edge name -> CSR data positions after sorting indices
    mat.sort_indices()
    name_to_pos: dict[str, list[int]] = {}
    for u, v, _w, name in TOY_EDGES:
        for a, b in ((u, v), (v, u)):
            start, end = mat.indptr[a], mat.indptr[a + 1]
            matches = np.where(mat.indices[start:end] == b)[0]
            if len(matches):
                name_to_pos.setdefault(name, []).append(int(start + matches[0]))
    return mat, name_to_pos
