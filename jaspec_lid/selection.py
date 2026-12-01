"""Label-free choice of the evaluation time and threshold.

The transition mass ``T(t, tau; eps)`` is the fraction of the empirical
singular-value measure of ``J_t`` that falls in ``[tau - eps, tau + eps]``,
averaged over the evaluated points. A threshold inside a spectral gap has
small transition mass. :func:`select_operating_point` picks ``(t, tau)``
from these curves only; ground-truth dimensions are not part of its
interface. :func:`oracle_operating_point` is a separate diagnostic that does
use ground truth, and its result must not be reported as an unsupervised
estimate.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from .exact import hard_count
from .slq import hill_count

Curves = Mapping[str, torch.Tensor]


def weighted_quantile(values: torch.Tensor, weights: torch.Tensor, quantile: float) -> float:
    """Return a weighted quantile, ignoring entries that are not finite or have no weight."""
    if not 0.0 <= quantile <= 1.0:
        raise ValueError(f"quantile must lie in [0, 1], got {quantile}")
    values = values.detach().cpu().double().reshape(-1)
    weights = weights.detach().cpu().double().reshape(-1)
    valid = torch.isfinite(values) & torch.isfinite(weights) & (weights > 0)
    values, weights = values[valid], weights[valid]
    if values.numel() == 0:
        raise ValueError("no finite values with positive weight")
    order = torch.argsort(values)
    values, weights = values[order], weights[order]
    cumulative = torch.cumsum(weights, dim=0)
    index = int(torch.searchsorted(cumulative, quantile * cumulative[-1], right=False).item())
    return float(values[min(index, values.numel() - 1)].item())


def threshold_grid(
    singular_values: torch.Tensor,
    *,
    weights: torch.Tensor | None = None,
    num_thresholds: int = 81,
    lower_quantile: float = 0.002,
    upper_quantile: float = 0.998,
    expansion: float = 1.5,
) -> torch.Tensor:
    """Return a logarithmic threshold grid that spans the empirical spectrum.

    The grid runs from the ``lower_quantile`` to the ``upper_quantile`` of
    the positive singular values (or SLQ nodes with ``weights``), widened by
    the factor ``expansion`` on each side.
    """
    if num_thresholds < 5:
        raise ValueError("num_thresholds must be at least 5")
    if expansion <= 1.0:
        raise ValueError("expansion must be greater than 1")
    values = singular_values.detach().cpu().double().reshape(-1)
    finite_positive = torch.isfinite(values) & (values > 0)
    values = values[finite_positive]
    if values.numel() == 0:
        raise ValueError("no finite positive singular values")
    if weights is None:
        low = float(torch.quantile(values, lower_quantile).item())
        high = float(torch.quantile(values, upper_quantile).item())
    else:
        flat_weights = weights.detach().cpu().double().reshape(-1)
        if flat_weights.numel() != finite_positive.numel():
            raise ValueError("weights must have as many elements as singular_values")
        flat_weights = flat_weights[finite_positive]
        low = weighted_quantile(values, flat_weights, lower_quantile)
        high = weighted_quantile(values, flat_weights, upper_quantile)
    smallest = float(values.min().item())
    largest = float(values.max().item())
    low = max(min(low / expansion, high), smallest * 0.5, 1e-8)
    high = max(high * expansion, low * 1.01)
    high = min(high, largest * expansion)
    return torch.logspace(math.log10(low), math.log10(high), steps=num_thresholds, dtype=torch.float64)


def _band_bounds(
    thresholds: torch.Tensor, *, epsilon: float, band: str
) -> tuple[torch.Tensor, torch.Tensor]:
    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive")
    if band == "absolute":
        return torch.clamp(thresholds - epsilon, min=0.0), thresholds + epsilon
    if band == "relative":
        if epsilon >= 1.0:
            raise ValueError("a relative epsilon must lie in (0, 1)")
        return thresholds * (1.0 - epsilon), thresholds * (1.0 + epsilon)
    raise ValueError(f"band must be 'absolute' or 'relative', got {band!r}")


def exact_curves(
    singular_values: torch.Tensor,
    thresholds: Sequence[float] | torch.Tensor,
    *,
    epsilon: float = 0.2,
    band: str = "absolute",
) -> dict[str, torch.Tensor]:
    """Hard counts and transition mass from exact singular values.

    Args:
        singular_values: Shape ``(N, D)`` at one time.
        thresholds: Positive thresholds, shape ``(T,)``.
        epsilon: Half-width of the band. The paper uses ``0.2`` in
            singular-value units (``band="absolute"``). With
            ``band="relative"`` the band is ``tau * (1 +/- epsilon)``.

    Returns:
        A dict with ``thresholds``; ``lid`` (``(N, T)``); ``mean_lid``; and
        the masses below, inside and above the band (``lower_spectral_mass``,
        ``transition_mass``, ``upper_spectral_mass``), each a fraction of all
        ``N * D`` singular values.
    """
    if singular_values.ndim != 2:
        raise ValueError("singular_values must have shape (N, D)")
    values = singular_values.detach().cpu().double()
    taus = torch.as_tensor(thresholds, dtype=torch.float64).reshape(-1)
    if torch.any(taus <= 0):
        raise ValueError("thresholds must be positive")
    lid = hard_count(values, taus)
    lower, upper = _band_bounds(taus, epsilon=epsilon, band=band)
    v = values[:, :, None]
    lower_mass = (v < lower).double().mean(dim=(0, 1))
    transition = ((v >= lower) & (v <= upper)).double().mean(dim=(0, 1))
    upper_mass = (v > upper).double().mean(dim=(0, 1))
    return {
        "thresholds": taus,
        "lid": lid,
        "mean_lid": lid.mean(dim=0),
        "transition_mass": transition,
        "transition_spectral_mass": transition,
        "lower_spectral_mass": lower_mass,
        "upper_spectral_mass": upper_mass,
    }


def slq_curves(
    nodes: torch.Tensor,
    weights: torch.Tensor,
    thresholds: Sequence[float] | torch.Tensor,
    *,
    ambient_dim: int,
    hill_power: int = 4,
    epsilon: float = 0.2,
    band: str = "absolute",
) -> dict[str, torch.Tensor]:
    """Hill counts and transition mass from SLQ nodes and weights.

    The band indicator is replaced by the difference of two Hill filters,
    ``phi_{tau + eps} - phi_{tau - eps}``, with the same steepness as the
    count. ``transition_spectral_mass`` and the side masses are fractions of
    each point's total quadrature mass, averaged over points; the selector
    uses these. ``transition_mass`` is the mean band count divided by ``D``.
    """
    if nodes.shape != weights.shape or nodes.ndim != 3:
        raise ValueError("nodes and weights must share shape (N, K, m)")
    if ambient_dim < 1:
        raise ValueError("ambient_dim must be positive")
    taus = torch.as_tensor(thresholds, dtype=torch.float64).reshape(-1)
    if torch.any(taus <= 0):
        raise ValueError("thresholds must be positive")
    nodes = nodes.detach().cpu().double()
    weights = weights.detach().cpu().double()
    lid = hill_count(nodes, weights, taus, p=hill_power)
    lower, upper = _band_bounds(taus, epsilon=epsilon, band=band)
    lower_count = hill_count(nodes, weights, lower.clamp_min(1e-8), p=hill_power)
    upper_count = hill_count(nodes, weights, upper, p=hill_power)
    transition_count = (upper_count - lower_count).clamp_min(0)
    total = weights.sum(dim=(1, 2)).clamp_min(1e-12)[:, None]
    return {
        "thresholds": taus,
        "lid": lid,
        "mean_lid": lid.mean(dim=0),
        "transition_mass": transition_count.mean(dim=0) / float(ambient_dim),
        "transition_spectral_mass": (transition_count / total).mean(dim=0),
        "lower_spectral_mass": (lower_count / total).mean(dim=0),
        "upper_spectral_mass": ((total - upper_count).clamp_min(0) / total).mean(dim=0),
    }


def _contiguous_true_runs(mask: torch.Tensor) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, value in enumerate(mask.tolist()):
        if value and start is None:
            start = index
        elif not value and start is not None:
            runs.append((start, index - 1))
            start = None
    if start is not None:
        runs.append((start, mask.numel() - 1))
    return runs


def _median_filter_1d(values: torch.Tensor, radius: int) -> torch.Tensor:
    """Median filter. Cells within ``radius`` of either end are set to ``inf``."""
    if radius < 0:
        raise ValueError("radius must be non-negative")
    if radius == 0:
        return values.clone()
    filtered = torch.full_like(values, float("inf"))
    if values.numel() < 2 * radius + 1:
        return filtered
    for index in range(radius, values.numel() - radius):
        filtered[index] = values[index - radius : index + radius + 1].median()
    return filtered


def _curve_records(
    curves_by_time: Mapping[float, Curves], *, ambient_dim: int, minimum_side_count: float, smoothing_radius: int
) -> list[dict[str, Any]]:
    if not curves_by_time:
        raise ValueError("curves_by_time cannot be empty")
    if ambient_dim < 1:
        raise ValueError("ambient_dim must be positive")
    if not 0.0 < minimum_side_count < ambient_dim / 2.0:
        raise ValueError("minimum_side_count must be positive and less than ambient_dim / 2")
    if smoothing_radius < 0:
        raise ValueError("smoothing_radius must be non-negative")
    minimum_side_mass = minimum_side_count / float(ambient_dim)
    records = []
    for time_index, (time_value, curves) in enumerate(curves_by_time.items()):
        taus = torch.as_tensor(curves["thresholds"], dtype=torch.float64)
        mean_lid = torch.as_tensor(curves["mean_lid"], dtype=torch.float64)
        transition = torch.as_tensor(
            curves.get("transition_spectral_mass", curves["transition_mass"]), dtype=torch.float64
        )
        lower = torch.as_tensor(curves["lower_spectral_mass"], dtype=torch.float64)
        upper = torch.as_tensor(curves["upper_spectral_mass"], dtype=torch.float64)
        fields = (taus, mean_lid, transition, lower, upper)
        if any(f.ndim != 1 for f in fields) or len({f.numel() for f in fields}) != 1:
            raise ValueError("curve fields must be vectors of equal length")
        smoothed = _median_filter_1d(transition, smoothing_radius)
        valid = (
            torch.isfinite(taus)
            & torch.isfinite(mean_lid)
            & torch.isfinite(transition)
            & torch.isfinite(smoothed)
            & torch.isfinite(lower)
            & torch.isfinite(upper)
            & (taus > 0)
            & (lower >= minimum_side_mass)
            & (upper >= minimum_side_mass)
        )
        log_taus = torch.log(taus)
        records.append(
            {
                "time_index": time_index,
                "time": float(time_value),
                "thresholds": taus,
                "log_thresholds": log_taus,
                "log_range": float((log_taus[-1] - log_taus[0]).clamp_min(1e-12)),
                "mean_lid": mean_lid,
                "transition": transition,
                "smoothed": smoothed,
                "lower": lower,
                "upper": upper,
                "valid": valid,
            }
        )
    return records


def _candidate(record: dict[str, Any], start: int, end: int, ambient_dim: int) -> dict[str, Any]:
    """Describe the run ``[start, end]`` by the grid cell nearest its log-scale midpoint."""
    log_taus = record["log_thresholds"]
    midpoint = 0.5 * (log_taus[start] + log_taus[end])
    interior = start + int(torch.argmin(torch.abs(log_taus[start : end + 1] - midpoint)).item())
    taus = record["thresholds"]
    return {
        "time_index": int(record["time_index"]),
        "time": float(record["time"]),
        "threshold_index": interior,
        "threshold": float(taus[interior]),
        "run_start_index": start,
        "run_end_index": end,
        "run_threshold_low": float(taus[start]),
        "run_threshold_high": float(taus[end]),
        "relative_log_width": float((log_taus[end] - log_taus[start]) / record["log_range"]),
        "transition_mass": float(record["transition"][interior]),
        "smoothed_transition_mass": float(record["smoothed"][interior]),
        "lower_spectral_mass": float(record["lower"][interior]),
        "upper_spectral_mass": float(record["upper"][interior]),
        "lower_spectral_count": float(record["lower"][interior] * ambient_dim),
        "upper_spectral_count": float(record["upper"][interior] * ambient_dim),
        "mean_lid": float(record["mean_lid"][interior]),
    }


def _tolerance(value: float, absolute: float, relative: float) -> float:
    return max(absolute, relative * max(abs(value), 1e-30))


def select_operating_point(
    curves_by_time: Mapping[float, Curves],
    *,
    ambient_dim: int,
    minimum_side_count: float = 1.0,
    smoothing_radius: int = 1,
    tie_absolute_tolerance: float = 1e-12,
    tie_relative_tolerance: float = 1e-6,
    allow_fallback: bool = True,
) -> dict[str, Any]:
    """Select ``(t, tau)`` from transition mass alone.

    For each time the transition-mass curve over the threshold grid is
    median-smoothed over ``2 * smoothing_radius + 1`` adjacent thresholds.
    A threshold is admissible when the spectral mass on each side of its band
    corresponds to at least ``minimum_side_count`` singular values. A run of
    admissible local minima is eligible when it does not touch either end of
    the grid and both neighbouring thresholds have strictly larger smoothed
    transition mass. Among eligible runs the one with the lowest transition
    mass is chosen; ties go to the wider run in log-threshold units and then
    to the earlier time in ``curves_by_time``. The returned threshold is the
    grid cell nearest the run's log-scale midpoint, the interior of the
    valley.

    If no run is eligible and ``allow_fallback`` is true, the admissible
    global minimum is returned (ties again resolved by the widest run and
    the earlier time) and ``used_fallback`` is set to true.

    Args:
        curves_by_time: ``{t: curves}`` from :func:`exact_curves` or
            :func:`slq_curves`, in the order in which ties are resolved.
        ambient_dim: Dimension ``D``.
        minimum_side_count: Minimum number of singular values on each side.

    Returns:
        A dict describing the selection, including ``time``, ``threshold``,
        ``mean_lid``, ``selection_basis`` and ``used_fallback``.
    """
    records = _curve_records(
        curves_by_time,
        ambient_dim=ambient_dim,
        minimum_side_count=minimum_side_count,
        smoothing_radius=smoothing_radius,
    )
    settings = {"minimum_side_count": float(minimum_side_count), "smoothing_radius": int(smoothing_radius)}
    candidates: list[dict[str, Any]] = []
    for record in records:
        smoothed, valid = record["smoothed"], record["valid"]
        size = smoothed.numel()
        local_minimum = torch.zeros_like(valid)
        for index in range(1, size - 1):
            if not bool(valid[index - 1 : index + 2].all()):
                continue
            value = float(smoothed[index])
            tol = _tolerance(value, tie_absolute_tolerance, tie_relative_tolerance)
            if value <= float(smoothed[index - 1]) + tol and value <= float(smoothed[index + 1]) + tol:
                local_minimum[index] = True
        for start, end in _contiguous_true_runs(local_minimum):
            if start == 0 or end == size - 1:
                continue
            run_minimum = float(smoothed[start : end + 1].min())
            tol = _tolerance(run_minimum, tie_absolute_tolerance, tie_relative_tolerance)
            left, right = float(smoothed[start - 1]), float(smoothed[end + 1])
            if not (bool(valid[start - 1]) and bool(valid[end + 1]) and left > run_minimum + tol and right > run_minimum + tol):
                continue
            candidates.append(
                {
                    **_candidate(record, start, end, ambient_dim),
                    "objective_transition_mass": run_minimum,
                    "left_transition_mass": left,
                    "right_transition_mass": right,
                    "selection_basis": "bracketed_valley",
                    "used_fallback": False,
                    **settings,
                }
            )

    if not candidates:
        if not allow_fallback:
            raise RuntimeError("no bracketed transition-mass valley was found")
        global_minimum = min(
            (float(r["smoothed"][r["valid"]].min()) for r in records if bool(r["valid"].any())),
            default=float("inf"),
        )
        if not math.isfinite(global_minimum):
            raise RuntimeError("no threshold has enough spectral mass on both sides")
        tol = _tolerance(global_minimum, tie_absolute_tolerance, tie_relative_tolerance)
        for record in records:
            tied = record["valid"] & (record["smoothed"] <= global_minimum + tol)
            for start, end in _contiguous_true_runs(tied):
                candidates.append(
                    {
                        **_candidate(record, start, end, ambient_dim),
                        "objective_transition_mass": global_minimum,
                        "left_transition_mass": None,
                        "right_transition_mass": None,
                        "selection_basis": "admissible_global_minimum",
                        "used_fallback": True,
                        **settings,
                    }
                )
        return max(candidates, key=lambda c: (c["relative_log_width"], -c["time_index"]))

    best = min(c["objective_transition_mass"] for c in candidates)
    tol = _tolerance(best, tie_absolute_tolerance, tie_relative_tolerance)
    tied = [c for c in candidates if c["objective_transition_mass"] <= best + tol]
    return max(tied, key=lambda c: (c["relative_log_width"], -c["time_index"]))


def oracle_operating_point(
    curves_by_time: Mapping[float, Curves],
    ground_truth_lid: torch.Tensor,
) -> dict[str, Any]:
    """Return the grid cell with the smallest mean absolute error.

    This uses the ground-truth dimensions. It shows how well the best cell of
    the grid could do and is not a label-free estimate. Ties go to the
    earlier time and then to the smaller threshold.
    """
    gt = torch.as_tensor(ground_truth_lid, dtype=torch.float64).reshape(-1)
    best: dict[str, Any] | None = None
    for time_index, (time_value, curves) in enumerate(curves_by_time.items()):
        lid = torch.as_tensor(curves["lid"], dtype=torch.float64)
        if lid.shape[0] != gt.numel():
            raise ValueError("ground_truth_lid must have one entry per evaluated point")
        mae = (lid - gt[:, None]).abs().mean(dim=0)
        index = int(torch.argmin(mae).item())
        if best is None or float(mae[index]) < best["mae"]:
            best = {
                "time_index": time_index,
                "time": float(time_value),
                "threshold_index": index,
                "threshold": float(curves["thresholds"][index]),
                "mae": float(mae[index]),
                "mean_lid": float(lid[:, index].mean()),
                "selection_basis": "oracle_ground_truth",
            }
    assert best is not None
    return best
