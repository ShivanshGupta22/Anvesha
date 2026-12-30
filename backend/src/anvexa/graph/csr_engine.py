"""T16: CSR compiler + precomputed reverse permutation + np.inf masker."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from anvexa import MIN_W
from anvexa.graph.multimodal import EdgeFlag, EdgeLayer, EdgeList, ModeView


@dataclass
class GraphBundle:
    """Canonical A3 CSR graph bundle with precomputed reverse permutation."""

    n_nodes: int
    indptr: np.ndarray
    indices: np.ndarray
    edge_id_of_csr_pos: np.ndarray
    rev_indptr: np.ndarray
    rev_indices: np.ndarray
    rev_pos_to_edge_id: np.ndarray
    w_walk: np.ndarray
    w_vehicle: np.ndarray
    w_transit: np.ndarray
    layer: np.ndarray
    flags: np.ndarray
    len_m: np.ndarray
    hand_m: np.ndarray
    slope_pct: np.ndarray
    osm_way_id: np.ndarray
    route_pattern_id: np.ndarray
    seg_indptr: np.ndarray
    seg_road_edge_ids: np.ndarray
    node_xy: np.ndarray
    node_kind: np.ndarray

    @property
    def n_edges(self) -> int:
        return int(len(self.w_walk))


def _build_csr_arrays(n_nodes: int, row: np.ndarray, col: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build (indptr, indices, csr_pos_to_edge_id) sorted by (row, col) with int32 indices."""
    m = len(row)
    if m == 0:
        return (
            np.zeros(n_nodes + 1, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
        )
    order = np.lexsort((col, row)).astype(np.int32)
    row_s = row[order]
    col_s = col[order].astype(np.int32)
    counts = np.bincount(row_s, minlength=n_nodes).astype(np.int32)
    indptr = np.empty(n_nodes + 1, dtype=np.int32)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    return indptr, col_s, order


def _validate_weights(arr: np.ndarray, name: str) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64)
    if np.any(np.isnan(out)):
        raise ValueError(f"{name} contains NaN weights; use np.inf for disabled edges")
    finite = np.isfinite(out)
    if np.any(out[finite] < MIN_W):
        raise ValueError(f"{name} contains finite weights < MIN_W ({MIN_W}); zero-weight edges are forbidden")
    return out


def compile_csr_bundle(edges: EdgeList) -> GraphBundle:
    """Compile EdgeList into GraphBundle with precomputed forward & reverse CSR permutations."""
    w_walk = _validate_weights(edges.w_walk, "w_walk")
    w_vehicle = _validate_weights(edges.w_vehicle, "w_vehicle")
    w_transit = _validate_weights(edges.w_transit, "w_transit")

    # Precompute forward and reverse CSR structures once (never call .T/.tocsr() per scenario)
    indptr, indices, edge_id_of_csr_pos = _build_csr_arrays(edges.n_nodes, edges.u, edges.v)
    rev_indptr, rev_indices, rev_pos_to_edge_id = _build_csr_arrays(edges.n_nodes, edges.v, edges.u)

    return GraphBundle(
        n_nodes=int(edges.n_nodes),
        indptr=indptr,
        indices=indices,
        edge_id_of_csr_pos=edge_id_of_csr_pos,
        rev_indptr=rev_indptr,
        rev_indices=rev_indices,
        rev_pos_to_edge_id=rev_pos_to_edge_id,
        w_walk=w_walk,
        w_vehicle=w_vehicle,
        w_transit=w_transit,
        layer=np.asarray(edges.layer, dtype=np.uint8),
        flags=np.asarray(edges.flags, dtype=np.uint32),
        len_m=np.asarray(edges.len_m, dtype=np.float32),
        hand_m=np.asarray(edges.hand_m, dtype=np.float32),
        slope_pct=np.asarray(edges.slope_pct, dtype=np.float32),
        osm_way_id=np.asarray(edges.osm_way_id, dtype=np.int64),
        route_pattern_id=np.asarray(edges.route_pattern_id, dtype=np.int32),
        seg_indptr=np.asarray(edges.seg_indptr, dtype=np.int32),
        seg_road_edge_ids=np.asarray(edges.seg_road_edge_ids, dtype=np.int32),
        node_xy=np.asarray(edges.node_xy, dtype=np.float64),
        node_kind=np.asarray(edges.node_kind, dtype=np.uint8),
    )


def propagate_bus_closures(bundle: GraphBundle, disabled_edges: np.ndarray) -> np.ndarray:
    """Disable any bus/transit edge whose mapped road segment contains a disabled edge.

    Vectorized pure-NumPy CSR reduction (``np.maximum.reduceat`` over non-empty
    segments) handling zero-length segments, empty masks, and non-contiguous
    ``seg_indptr`` slices cleanly.
    """
    out = np.asarray(disabled_edges, dtype=bool).copy()
    seg_ids = bundle.seg_road_edge_ids
    seg_indptr = bundle.seg_indptr
    if len(seg_ids) == 0 or len(seg_indptr) <= 1 or len(out) == 0:
        return out
    if not np.any(out):
        return out
    n_check = min(bundle.n_edges, len(out), len(seg_indptr) - 1)
    if n_check <= 0:
        return out

    starts = seg_indptr[:n_check]
    ends = seg_indptr[1 : n_check + 1]
    nonempty = np.flatnonzero(starts < ends)
    if nonempty.size == 0:
        return out

    seg_starts = starts[nonempty]
    seg_ends = ends[nonempty]
    # Fast path for standard contiguous monotone CSR segments (zero gaps between non-empty segments).
    if seg_starts.size == 1 or bool(np.all(seg_starts[1:] == seg_ends[:-1])):
        base = int(seg_starts[0])
        stop = int(seg_ends[-1])
        hits = out[seg_ids[base:stop]]
        blocked_seg = np.maximum.reduceat(hits, seg_starts - base)
        out[nonempty[blocked_seg]] = True
        return out

    # Non-contiguous CSR fallback (pure NumPy, zero Python loop over edges).
    lengths = seg_ends - seg_starts
    offsets = np.cumsum(lengths, dtype=np.int64) - lengths
    total = int(offsets[-1] + lengths[-1])
    group_starts = np.repeat(seg_starts - offsets, lengths)
    packed_idx = group_starts + np.arange(total, dtype=np.int64)
    hits = out[seg_ids[packed_idx]]
    blocked_seg = np.maximum.reduceat(hits, offsets)
    out[nonempty[blocked_seg]] = True
    return out


def apply_edge_mask(
    edge_weights: np.ndarray,
    disabled_edges: np.ndarray | None,
    pos_to_edge_id: np.ndarray,
) -> np.ndarray:
    """Project per-edge weights into CSR data array order and mask disabled edges to np.inf."""
    data = edge_weights[pos_to_edge_id].astype(np.float64, copy=True)
    if disabled_edges is not None:
        mask_csr = np.asarray(disabled_edges, dtype=bool)[pos_to_edge_id]
        data[mask_csr] = np.inf
    return data


def build_view_weights(
    bundle: GraphBundle,
    view: ModeView | str,
    disabled_edges: np.ndarray | None = None,
    *,
    reverse: bool = True,
    step_free: bool = False,
    slope_cap_pct: float = 8.0,
    safety_mode: bool = False,
    safety_lit_factor: float = 1.0,
    safety_unknown_factor: float = 1.6,
    safety_unlit_factor: float = 3.5,
    steps_multiplier: float = 1.5,
) -> np.ndarray:
    """Return float64 CSR weight array for the requested ModeView using precomputed permutations."""
    mode = ModeView(view)
    if mode is ModeView.VEHICLE:
        base = bundle.w_vehicle.copy()
    elif mode is ModeView.WALK:
        base = bundle.w_walk.copy()
    else:  # WALK_TRANSIT
        # Element-wise minimum over walk and transit edge weights (never 0.0)
        base = np.minimum(bundle.w_walk, bundle.w_transit)

    # Apply walk-specific modifiers for WALK and WALK_TRANSIT walk/transfer edges
    if mode in (ModeView.WALK, ModeView.WALK_TRANSIT):
        is_walk_like = (bundle.layer == EdgeLayer.WALK) | (bundle.layer == EdgeLayer.TRANSFER)
        has_steps = (bundle.flags & np.uint32(EdgeFlag.STEPS)) != 0
        if step_free:
            steep = np.abs(bundle.slope_pct) > slope_cap_pct
            base[is_walk_like & (has_steps | steep)] = np.inf
        elif steps_multiplier != 1.0:
            if not math.isfinite(float(steps_multiplier)) or float(steps_multiplier) <= 0.0:
                raise ValueError(f"steps_multiplier must be finite and > 0, got {steps_multiplier!r}")
            sel = is_walk_like & has_steps & np.isfinite(base)
            base[sel] = np.maximum(MIN_W, base[sel] * float(steps_multiplier))

        if safety_mode:
            for name, fac in (
                ("safety_lit_factor", safety_lit_factor),
                ("safety_unlit_factor", safety_unlit_factor),
                ("safety_unknown_factor", safety_unknown_factor),
            ):
                if not math.isfinite(float(fac)) or float(fac) <= 0.0:
                    raise ValueError(f"{name} must be finite and > 0, got {fac!r}")
            is_lit = (bundle.flags & np.uint32(EdgeFlag.LIT)) != 0
            is_unlit = (bundle.flags & np.uint32(EdgeFlag.UNLIT)) != 0
            is_unknown = ~is_lit & ~is_unlit
            sel_lit = is_walk_like & is_lit & np.isfinite(base)
            sel_unlit = is_walk_like & is_unlit & np.isfinite(base)
            sel_unk = is_walk_like & is_unknown & np.isfinite(base)
            base[sel_lit] = np.maximum(MIN_W, base[sel_lit] * float(safety_lit_factor))
            base[sel_unlit] = np.maximum(MIN_W, base[sel_unlit] * float(safety_unlit_factor))
            base[sel_unk] = np.maximum(MIN_W, base[sel_unk] * float(safety_unknown_factor))

    # Propagate road closures onto bus/transit segments only when transit edges are active
    effective_disabled = None
    if disabled_edges is not None:
        if mode is ModeView.WALK_TRANSIT:
            effective_disabled = propagate_bus_closures(bundle, disabled_edges)
        else:
            effective_disabled = disabled_edges

    pos_map = bundle.rev_pos_to_edge_id if reverse else bundle.edge_id_of_csr_pos
    return apply_edge_mask(base, effective_disabled, pos_map)


def csr_matrix_view(bundle: GraphBundle, data: np.ndarray, *, reverse: bool = True) -> sp.csr_matrix:
    """Zero-copy scipy CSR matrix view wrapping precomputed indptr/indices."""
    indptr = bundle.rev_indptr if reverse else bundle.indptr
    indices = bundle.rev_indices if reverse else bundle.indices
    return sp.csr_matrix((data, indices, indptr), shape=(bundle.n_nodes, bundle.n_nodes), copy=False)
