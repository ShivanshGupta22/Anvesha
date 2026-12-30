"""T20: Five core accessibility KPIs + survivorship-bias-free fixed-cohort breakdowns."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Weighted quantile in [0, 1]; returns np.nan if no positive-weight finite values."""
    qf = float(q)
    if not (0.0 <= qf <= 1.0):
        raise ValueError(f"q must be in [0, 1], got {q!r}")
    vals = np.asarray(values, dtype=np.float64)
    wts = np.asarray(weights, dtype=np.float64)
    mask = np.isfinite(vals) & np.isfinite(wts) & (wts > 0)
    if not np.any(mask):
        return float("nan")
    vals, wts = vals[mask], wts[mask]
    order = np.argsort(vals)
    vals, wts = vals[order], wts[order]
    cdf = np.cumsum(wts) / np.sum(wts)
    idx = int(np.searchsorted(cdf, qf, side="left"))
    return float(vals[min(idx, len(vals) - 1)])


DEFAULT_CONNECT_LIMITS_S: dict[str, float] = {
    "hospital": 1800.0,
    "school": 1500.0,
    "market": 1800.0,
}
DEFAULT_SEARCH_LIMIT_S = 7200.0
DELAY_THRESHOLD_S = 600.0


@dataclass
class KPIReport:
    """Five canonical KPIs plus extra v3 sensitivity, two-limit & cohort breakdowns."""

    limit_s: float
    total_pop: float
    reachable_pop_base: float
    reachable_pop_scenario: float
    people_cut_off: float
    pct_cut_off: float
    baseline_mean_s: float
    reachable_only_mean_s: float
    fixed_cohort_delta_s: float
    newly_unreachable_pop: float
    always_unreachable_pop: float
    p50_base_s: float
    p90_base_s: float
    p50_scenario_fixed_s: float
    p90_scenario_fixed_s: float
    sensitivity: list[dict[str, float]] = field(default_factory=list)
    worst_hex_indices: list[int] = field(default_factory=list)
    by_ward: dict[str, dict[str, float]] = field(default_factory=dict)
    connect_limit_s: float = 1800.0
    search_limit_s: float = DEFAULT_SEARCH_LIMIT_S
    excess_time_p90_s: float = float("nan")
    person_minutes_lost: float = 0.0
    share_delayed_gt_600s: float = 0.0


def _core_numbers(
    base: np.ndarray,
    scen: np.ndarray,
    pop: np.ndarray,
    limit_s: float,
    *,
    search_limit_s: float = DEFAULT_SEARCH_LIMIT_S,
    use_search_for_fixed: bool = False,
) -> dict[str, float]:
    base_reach = np.isfinite(base) & (base <= limit_s)
    scen_reach = np.isfinite(scen) & (scen <= limit_s)
    scen_finite = np.isfinite(scen) & (scen <= search_limit_s)
    cut_off = base_reach & ~scen_reach
    delayed_cohort = base_reach & scen_finite
    fixed = delayed_cohort if use_search_for_fixed else (base_reach & scen_reach)
    always_unreach = ~base_reach

    pop_base = float(np.sum(pop[base_reach]))
    pop_scen = float(np.sum(pop[scen_reach]))
    pop_cut = float(np.sum(pop[cut_off]))
    pop_fixed = float(np.sum(pop[fixed]))
    pop_always = float(np.sum(pop[always_unreach]))

    pct_cut = (pop_cut / pop_base) if pop_base > 0 else 0.0
    base_mean = float(np.sum(pop[base_reach] * base[base_reach]) / pop_base) if pop_base > 0 else float("nan")
    scen_mean_reach_only = (
        float(np.sum(pop[scen_reach] * scen[scen_reach]) / pop_scen) if pop_scen > 0 else float("nan")
    )
    fixed_delta = (
        float(np.sum(pop[fixed] * (scen[fixed] - base[fixed])) / pop_fixed) if pop_fixed > 0 else float("nan")
    )
    newly_unreach = float(np.sum(pop[base_reach & ~scen_finite]))

    excess = np.maximum(0.0, scen[delayed_cohort] - base[delayed_cohort])
    delay_pop = pop[delayed_cohort]
    excess_p90 = weighted_quantile(excess, delay_pop, 0.9)
    person_min_lost = float(np.sum(delay_pop * excess) / 60.0)
    share_delayed = (
        float(np.sum(delay_pop[excess > DELAY_THRESHOLD_S]) / pop_base) if pop_base > 0 else 0.0
    )

    return {
        "limit_s": float(limit_s),
        "reachable_pop_base": pop_base,
        "reachable_pop_scenario": pop_scen,
        "people_cut_off": pop_cut,
        "pct_cut_off": float(pct_cut),
        "baseline_mean_s": base_mean,
        "reachable_only_mean_s": scen_mean_reach_only,
        "fixed_cohort_delta_s": fixed_delta,
        "newly_unreachable_pop": newly_unreach,
        "always_unreachable_pop": pop_always,
        "excess_time_p90_s": excess_p90,
        "person_minutes_lost": person_min_lost,
        "share_delayed_gt_600s": share_delayed,
    }


def compute_kpis(
    base_times: np.ndarray,
    scenario_times: np.ndarray,
    hex_pop: np.ndarray,
    limit_s: float = 1800.0,
    *,
    connect_limit_s: float | None = None,
    search_limit_s: float | None = None,
    ward_ids: list[str] | None = None,
    sensitivities_s: tuple[float, ...] = (900.0, 1800.0, 2700.0, 3600.0),
    top_n_worst: int = 10,
) -> KPIReport:
    """Compute the 5 core KPIs, two-limit excess-time metrics, and v3 breakdowns.

    When ``search_limit_s`` is provided explicitly, fixed-cohort delay KPIs
    (``fixed_cohort_delta_s``, ``p50_scenario_fixed_s``, ``p90_scenario_fixed_s``)
    include late arrivals up to ``search_limit_s`` instead of truncating at ``connect_limit_s``.
    Excess-time KPIs (``excess_time_p90_s``, ``person_minutes_lost``,
    ``share_delayed_gt_600s``) always use ``eff_search`` (default 7200.0 s).
    """
    base = np.asarray(base_times, dtype=np.float64)
    scen = np.asarray(scenario_times, dtype=np.float64)
    pop = np.asarray(hex_pop, dtype=np.float64)
    if not (base.shape == scen.shape == pop.shape):
        raise ValueError("base_times, scenario_times, and hex_pop must share the same shape")

    eff_connect = float(connect_limit_s if connect_limit_s is not None else limit_s)
    use_search_for_fixed = search_limit_s is not None
    eff_search = float(search_limit_s if search_limit_s is not None else DEFAULT_SEARCH_LIMIT_S)
    if eff_search < eff_connect:
        raise ValueError(
            f"search_limit_s ({eff_search}) must be >= connect_limit_s ({eff_connect})"
        )

    core = _core_numbers(
        base,
        scen,
        pop,
        eff_connect,
        search_limit_s=eff_search,
        use_search_for_fixed=use_search_for_fixed,
    )
    base_reach = np.isfinite(base) & (base <= eff_connect)
    scen_reach = np.isfinite(scen) & (scen <= eff_connect)
    scen_finite = np.isfinite(scen) & (scen <= eff_search)
    fixed = (base_reach & scen_finite) if use_search_for_fixed else (base_reach & scen_reach)
    cut_off = base_reach & ~scen_reach

    sens = [
        _core_numbers(
            base,
            scen,
            pop,
            float(s),
            search_limit_s=eff_search,
            use_search_for_fixed=use_search_for_fixed,
        )
        for s in sensitivities_s
    ]

    # Top cut-off hexes sorted by population
    cut_idx = np.flatnonzero(cut_off)
    if cut_idx.size > 0:
        order = np.argsort(-pop[cut_idx])[:top_n_worst]
        worst = [int(cut_idx[i]) for i in order]
    else:
        worst = []

    by_ward: dict[str, dict[str, float]] = {}
    if ward_ids is not None:
        if len(ward_ids) != len(pop):
            raise ValueError("ward_ids length must match hex_pop length")
        w_arr = np.asarray(ward_ids)
        for w in np.unique(w_arr):
            m = w_arr == w
            by_ward[str(w)] = _core_numbers(
                base[m],
                scen[m],
                pop[m],
                eff_connect,
                search_limit_s=eff_search,
                use_search_for_fixed=use_search_for_fixed,
            )

    return KPIReport(
        limit_s=eff_connect,
        total_pop=float(np.sum(pop)),
        reachable_pop_base=core["reachable_pop_base"],
        reachable_pop_scenario=core["reachable_pop_scenario"],
        people_cut_off=core["people_cut_off"],
        pct_cut_off=core["pct_cut_off"],
        baseline_mean_s=core["baseline_mean_s"],
        reachable_only_mean_s=core["reachable_only_mean_s"],
        fixed_cohort_delta_s=core["fixed_cohort_delta_s"],
        newly_unreachable_pop=core["newly_unreachable_pop"],
        always_unreachable_pop=core["always_unreachable_pop"],
        p50_base_s=weighted_quantile(base[base_reach], pop[base_reach], 0.5),
        p90_base_s=weighted_quantile(base[base_reach], pop[base_reach], 0.9),
        p50_scenario_fixed_s=weighted_quantile(scen[fixed], pop[fixed], 0.5),
        p90_scenario_fixed_s=weighted_quantile(scen[fixed], pop[fixed], 0.9),
        sensitivity=sens,
        worst_hex_indices=worst,
        by_ward=by_ward,
        connect_limit_s=eff_connect,
        search_limit_s=eff_search,
        excess_time_p90_s=core["excess_time_p90_s"],
        person_minutes_lost=core["person_minutes_lost"],
        share_delayed_gt_600s=core["share_delayed_gt_600s"],
    )
