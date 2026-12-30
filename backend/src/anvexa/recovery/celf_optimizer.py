"""T22B: Precomputed boolean coverage sets (open-road ride time r) & T22: CELF lazy greedy."""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np


@dataclass
class CelfResult:
    selected_indices: list[int]
    total_gain: float
    marginal_gains: list[float]
    eval_count: int


def build_coverage_matrix(
    hex_cut_off: np.ndarray,
    walk_to_cand_s: np.ndarray,
    open_road_cand_to_fac_s: np.ndarray,
    *,
    shuttle_wait_s: float = 300.0,
    limit_s: float = 1800.0,
) -> np.ndarray:
    """T22B: Build boolean coverage matrix (H, C) using open-road ride time r (not mutated graph).

    Candidate c covers cut-off hex h iff:
      walk_to_cand_s[h, c] + shuttle_wait_s + open_road_cand_to_fac_s[c] <= limit_s
    """
    cut = np.asarray(hex_cut_off, dtype=bool)
    walk = np.asarray(walk_to_cand_s, dtype=np.float64)
    ride = np.asarray(open_road_cand_to_fac_s, dtype=np.float64)
    if walk.ndim != 2 or ride.ndim != 1 or walk.shape[0] != cut.shape[0] or walk.shape[1] != ride.shape[0]:
        raise ValueError("Incompatible shapes for walk_to_cand_s, open_road_cand_to_fac_s, hex_cut_off")
    total_s = walk + float(shuttle_wait_s) + ride[None, :]
    return cut[:, None] & np.isfinite(total_s) & (total_s <= float(limit_s))


def greedy_select(coverage: np.ndarray, weights: np.ndarray, k: int) -> CelfResult:
    """Reference plain greedy set-cover maximizer (ties broken by lowest candidate index)."""
    cov = np.asarray(coverage, dtype=bool)
    w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    if cov.ndim != 2 or w.ndim != 1 or cov.shape[0] != w.shape[0]:
        raise ValueError("coverage must be (H, C) and weights must be (H,)")
    n_h, n_c = cov.shape
    k_eff = max(0, min(int(k), n_c))

    covered = np.zeros(n_h, dtype=bool)
    used = np.zeros(n_c, dtype=bool)
    selected: list[int] = []
    gains: list[float] = []
    evals = 0

    for _ in range(k_eff):
        best_idx = -1
        best_gain = -1.0
        for c in range(n_c):
            if used[c]:
                continue
            evals += 1
            gain = float(np.sum(w[cov[:, c] & ~covered]))
            if gain > best_gain:
                best_gain = gain
                best_idx = c
        if best_idx < 0:
            break
        used[best_idx] = True
        covered |= cov[:, best_idx]
        selected.append(best_idx)
        gains.append(best_gain)

    return CelfResult(
        selected_indices=selected,
        total_gain=float(sum(gains)),
        marginal_gains=gains,
        eval_count=evals,
    )


def celf_select(coverage: np.ndarray, weights: np.ndarray, k: int) -> CelfResult:
    """T22: CELF lazy greedy (Leskovec et al. 2007) matching plain greedy exactly."""
    cov = np.asarray(coverage, dtype=bool)
    w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    if cov.ndim != 2 or w.ndim != 1 or cov.shape[0] != w.shape[0]:
        raise ValueError("coverage must be (H, C) and weights must be (H,)")
    n_h, n_c = cov.shape
    k_eff = max(0, min(int(k), n_c))
    if k_eff == 0:
        return CelfResult(selected_indices=[], total_gain=0.0, marginal_gains=[], eval_count=0)

    # Heap entries: (-marginal_gain, cand_idx, last_updated_step)
    heap: list[tuple[float, int, int]] = []
    evals = 0
    for c in range(n_c):
        g = float(np.sum(w[cov[:, c]]))
        evals += 1
        heapq.heappush(heap, (-g, c, 0))

    covered = np.zeros(n_h, dtype=bool)
    selected: list[int] = []
    gains: list[float] = []

    for step in range(k_eff):
        while heap:
            neg_g, c, updated = heapq.heappop(heap)
            if updated == step:
                g = -neg_g
                selected.append(c)
                gains.append(g)
                covered |= cov[:, c]
                break
            new_g = float(np.sum(w[cov[:, c] & ~covered]))
            evals += 1
            heapq.heappush(heap, (-new_g, c, step))

    return CelfResult(
        selected_indices=selected,
        total_gain=float(sum(gains)),
        marginal_gains=gains,
        eval_count=evals,
    )
