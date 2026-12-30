"""T17: Reverse multi-source Dijkstra router (limit >= 3600 s for 60-min sensitivity)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.sparse.csgraph import dijkstra

from anvexa.graph.csr_engine import GraphBundle, build_view_weights, csr_matrix_view
from anvexa.graph.multimodal import ModeView

MIN_ROUTE_LIMIT_S = 3600.0
DEFAULT_SEARCH_LIMIT_S = 7200.0


@dataclass
class RouteResult:
    dist: np.ndarray
    predecessors: np.ndarray | None
    sources: np.ndarray | None
    limit_s: float


def route_reverse_multisource(
    bundle: GraphBundle,
    facility_nodes: np.ndarray | list[int],
    rev_weights: np.ndarray,
    *,
    limit_s: float = DEFAULT_SEARCH_LIMIT_S,
    search_limit_s: float | None = None,
    return_predecessors: bool = True,
) -> RouteResult:
    """Run reverse multi-source Dijkstra from facility_nodes on precomputed reverse CSR.

    Enforces effective search limit >= 3600.0 s (default 7200.0 s) so late arrivals beyond
    connect_limit_s remain finite for excess-time metrics and 60-min sensitivity sweeps.
    """
    raw_limit = search_limit_s if search_limit_s is not None else limit_s
    if not math.isfinite(float(raw_limit)):
        raise ValueError(f"limit_s must be finite, got {raw_limit!r}")
    eff_limit = float(max(raw_limit, MIN_ROUTE_LIMIT_S))
    src = np.unique(np.asarray(facility_nodes, dtype=np.int32))
    if src.size == 0:
        return RouteResult(
            dist=np.full(bundle.n_nodes, np.inf, dtype=np.float64),
            predecessors=np.full(bundle.n_nodes, -9999, dtype=np.int32) if return_predecessors else None,
            sources=np.full(bundle.n_nodes, -9999, dtype=np.int32) if return_predecessors else None,
            limit_s=eff_limit,
        )

    mat = csr_matrix_view(bundle, rev_weights, reverse=True)
    out = dijkstra(
        mat,
        directed=True,
        indices=src,
        limit=eff_limit,
        min_only=True,
        return_predecessors=return_predecessors,
    )
    if return_predecessors:
        dist, pred, srcs = out
        return RouteResult(dist=dist, predecessors=pred, sources=srcs, limit_s=eff_limit)
    return RouteResult(dist=out, predecessors=None, sources=None, limit_s=eff_limit)


def route_all_views(
    bundle: GraphBundle,
    facility_nodes: np.ndarray | list[int],
    *,
    views: tuple[ModeView, ...] = (ModeView.VEHICLE, ModeView.WALK_TRANSIT, ModeView.WALK),
    disabled_edges: np.ndarray | None = None,
    limit_s: float = DEFAULT_SEARCH_LIMIT_S,
    search_limit_s: float | None = None,
    step_free: bool = False,
    safety_mode: bool = False,
    return_predecessors: bool = False,
) -> tuple[np.ndarray, dict[str, RouteResult]]:
    """Compute separate mode views and return their element-wise minimum travel time."""
    results: dict[str, RouteResult] = {}
    best = np.full(bundle.n_nodes, np.inf, dtype=np.float64)
    for view in views:
        rw = build_view_weights(
            bundle,
            view,
            disabled_edges=disabled_edges,
            reverse=True,
            step_free=step_free,
            safety_mode=safety_mode,
        )
        res = route_reverse_multisource(
            bundle,
            facility_nodes,
            rw,
            limit_s=limit_s,
            search_limit_s=search_limit_s,
            return_predecessors=return_predecessors,
        )
        results[view.value] = res
        np.minimum(best, res.dist, out=best)
    return best, results


def reconstruct_path(predecessors: np.ndarray, origin_node: int, max_steps: int = 10000) -> list[int]:
    """Trace forward path from origin_node to its nearest facility source via reverse predecessors."""
    cur = int(origin_node)
    n = len(predecessors)
    if cur < 0 or cur >= n:
        return []
    path = [cur]
    seen: set[int] = {cur}
    for _ in range(max_steps):
        nxt = int(predecessors[cur])
        if nxt < 0 or nxt >= n or nxt in seen:
            break
        seen.add(nxt)
        path.append(nxt)
        cur = nxt
    return path
