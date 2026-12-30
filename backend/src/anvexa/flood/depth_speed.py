"""Track 0.6: Depth-dependent speed reduction and global congestion multiplier.

Default mode stays **off** (``depth_speed_enabled=False``), preserving the binary
closure view used across baseline snapshots and presets.

Literature reference:
    Pregnolato, M., Ford, A., Wilkinson, S. M., & Dawson, R. J. (2017).
    "The impact of flooding on road transport: A depth-disruption function."
    *Transportation Research Part D: Transport and Environment*, 55, 67-81.

.. note::
   **Literature reference — verify exact quadratic polynomial coefficients
   against primary paper before final claim.** The primary PDF is not stored on
   disk in this offline workspace. Accordingly, :func:`depth_to_speed_factor`
   uses an explicit, transparently documented normalized quadratic surrogate
   ``(1 - depth_m / closure_depth_m) ** 2`` on ``[0, closure_depth_m)`` with
   standard car-closure threshold ``closure_depth_m = 0.30 m`` (depth >= 0.30 m
   yields speed factor ``0.0`` and closed edge travel time ``np.inf``).
   It is smooth, strictly monotone decreasing on ``[0, 0.30)``, equals ``1.0``
   at ``0.0 m``, and reaches ``0.0`` smoothly at ``0.30 m``.
"""

from __future__ import annotations

import math

import numpy as np

from anvexa import MIN_W

DEFAULT_CLOSURE_DEPTH_M: float = 0.30
CURVE_KIND: str = "normalized_quadratic_surrogate"
LITERATURE_REFERENCE: str = (
    "Pregnolato et al. (2017), Transportation Research Part D 55:67-81 "
    "(literature reference — verify exact quadratic polynomial coefficients "
    "against primary paper before final claim)"
)


def _validate_congestion_factor(congestion_factor: float) -> float:
    c = float(congestion_factor)
    if not math.isfinite(c) or c < 1.0:
        raise ValueError(f"congestion_factor must be finite and >= 1.0 (1.0 = off), got {congestion_factor!r}")
    return c


def _validate_closure_depth_m(closure_depth_m: float) -> float:
    d = float(closure_depth_m)
    if not math.isfinite(d) or d <= 0.0:
        raise ValueError(f"closure_depth_m must be finite and > 0.0, got {closure_depth_m!r}")
    return d


def compute_water_depth_m(hand_m: np.ndarray, stage_m: float) -> np.ndarray:
    """Compute water depth in metres: ``max(0, stage_m - hand_m)``.

    Unknown/NaN ``hand_m`` entries remain ``np.nan`` so callers can handle them
    honestly without fabricating dryness or flooding. When ``stage_m <= 0.0``,
    finite HAND entries have depth ``0.0``.
    """
    h = np.asarray(hand_m, dtype=np.float64)
    stage = float(stage_m)
    if not math.isfinite(stage):
        raise ValueError(f"stage_m must be finite, got {stage_m!r}")

    is_nan = np.isnan(h)
    if stage <= 0.0:
        out = np.zeros(h.shape, dtype=np.float64)
        out[is_nan] = np.nan
        return out

    out = np.full(h.shape, np.nan, dtype=np.float64)
    valid = ~is_nan
    out[valid] = np.maximum(0.0, stage - h[valid])
    return out


def depth_to_speed_factor(
    depth_m: np.ndarray,
    *,
    closure_depth_m: float = DEFAULT_CLOSURE_DEPTH_M,
) -> np.ndarray:
    """Map water depth (m) to a speed multiplier in ``[0.0, 1.0]``.

    - ``depth_m`` is NaN (unknown HAND): returns ``1.0`` (do not fabricate closure).
    - ``depth_m <= 0.0``: returns ``1.0`` (free-flow).
    - ``0.0 < depth_m < closure_depth_m``: returns ``(1.0 - depth_m / closure_depth_m) ** 2``
      (smooth, strictly monotone decreasing surrogate; see module citation note).
    - ``depth_m >= closure_depth_m`` (default ``0.30 m``): returns ``0.0`` (impassable / closed).
    """
    d_max = _validate_closure_depth_m(closure_depth_m)
    d = np.asarray(depth_m, dtype=np.float64)
    out = np.ones(d.shape, dtype=np.float64)

    finite = np.isfinite(d)
    pos_open = finite & (d > 0.0) & (d < d_max)
    closed = (finite & (d >= d_max)) | np.isposinf(d)

    if np.any(pos_open):
        ratio = d[pos_open] / d_max
        out[pos_open] = np.square(1.0 - ratio)
    if np.any(closed):
        out[closed] = 0.0
    return out


def apply_congestion_factor(
    weights: np.ndarray,
    congestion_factor: float = 1.0,
) -> np.ndarray:
    """Multiply finite edge travel times by ``congestion_factor >= 1.0``.

    Disabled edges (``np.inf``) stay ``np.inf``. NaN weights are rejected.
    Finite weights are clamped to ``>= MIN_W`` so zero-weight CSR traps cannot occur.
    """
    c = _validate_congestion_factor(congestion_factor)
    w = np.asarray(weights, dtype=np.float64)
    if np.any(np.isnan(w)):
        raise ValueError("weights contain NaN; use np.inf for disabled edges")
    out = w.copy()
    finite = np.isfinite(out)
    if np.any(finite):
        out[finite] = np.maximum(MIN_W, out[finite] * c)
    return out


def apply_depth_speed_weights(
    base_weights: np.ndarray,
    hand_m: np.ndarray,
    stage_m: float,
    *,
    depth_speed_enabled: bool = False,
    congestion_factor: float = 1.0,
    closure_depth_m: float = DEFAULT_CLOSURE_DEPTH_M,
    disabled_edges: np.ndarray | None = None,
) -> np.ndarray:
    """Apply optional depth-speed reduction and global congestion to edge travel times.

    Parameters
    ----------
    base_weights:
        Per-edge base travel times in seconds (``np.inf`` for disabled/other-layer edges).
    hand_m:
        Per-edge Height Above Nearest Drainage in metres (``np.nan`` for unknown).
    stage_m:
        Flood water stage in metres.
    depth_speed_enabled:
        Defaults to ``False`` (binary closure view). When ``True``, applies
        :func:`depth_to_speed_factor` to open finite edges and sets edges with
        ``depth_m >= closure_depth_m`` to ``np.inf``.
    congestion_factor:
        Global travel-time multiplier ``>= 1.0`` (``1.0`` = off).
    closure_depth_m:
        Car-closure threshold in metres (default ``0.30 m``).
    disabled_edges:
        Optional boolean closure mask whose ``True`` entries are forced to ``np.inf``.
    """
    c = _validate_congestion_factor(congestion_factor)
    d_max = _validate_closure_depth_m(closure_depth_m)

    w = np.asarray(base_weights, dtype=np.float64)
    h = np.asarray(hand_m, dtype=np.float64)
    if w.shape != h.shape:
        raise ValueError(f"base_weights shape {w.shape} != hand_m shape {h.shape}")
    if np.any(np.isnan(w)):
        raise ValueError("base_weights contain NaN; use np.inf for disabled edges")

    out = w.copy()
    if disabled_edges is not None:
        mask = np.asarray(disabled_edges, dtype=bool)
        if mask.shape != out.shape:
            raise ValueError(f"disabled_edges shape {mask.shape} != base_weights shape {out.shape}")
        out[mask] = np.inf

    if depth_speed_enabled:
        depth = compute_water_depth_m(h, stage_m)
        factor = depth_to_speed_factor(depth, closure_depth_m=d_max)
        closed = factor <= 0.0
        out[closed] = np.inf
        open_finite = np.isfinite(out) & (~closed)
        if np.any(open_finite):
            out[open_finite] = np.maximum(MIN_W, (out[open_finite] / factor[open_finite]) * c)
    else:
        finite = np.isfinite(out)
        if np.any(finite):
            out[finite] = np.maximum(MIN_W, out[finite] * c)

    return out
