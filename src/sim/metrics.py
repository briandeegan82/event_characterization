"""Metric computations for DVS detectability protocol."""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np


@dataclass(frozen=True)
class DetectabilityMetrics:
    integration_time_us: float
    patch_signal_fraction: float
    patch_on_fraction: float
    patch_off_fraction: float
    patch_refractory_blocked_fraction: float
    patch_ba_fraction: float
    patch_activated_fraction: float
    patch_unresponsive_fraction: float
    background_ba_on_fraction: float
    background_ba_off_fraction: float
    background_false_activation_fraction: float
    detectability_ratio: float
    active_state_detectability_ratio: float
    patch_to_background_ratio: float
    background_limited_ratio: float
    baseline_corrected_response: float
    on_latency_mean_us: float
    on_latency_std_us: float
    off_latency_mean_us: float
    off_latency_std_us: float
    on_off_asymmetry_index: float

    def to_dict(self) -> dict:
        return asdict(self)


def compute_metrics(
    integration_time_us: float,
    patch_signal_active: np.ndarray,
    patch_ba_active: np.ndarray,
    background_ba_active: np.ndarray,
    background_ba_on_active: np.ndarray | None = None,
    background_ba_off_active: np.ndarray | None = None,
    patch_on_active: np.ndarray | None = None,
    patch_off_active: np.ndarray | None = None,
    patch_refractory_blocked: np.ndarray | None = None,
    on_times_us: np.ndarray | None = None,
    off_times_us: np.ndarray | None = None,
    eps: float = 1e-12,
) -> DetectabilityMetrics:
    """Compute protocol metrics from simulated per-pixel activation arrays."""
    if len(patch_signal_active) != len(patch_ba_active):
        raise ValueError("patch signal and BA arrays must have equal length")
    if patch_on_active is None:
        patch_on_active = patch_signal_active
    if patch_off_active is None:
        patch_off_active = np.zeros_like(patch_signal_active, dtype=bool)
    if patch_refractory_blocked is None:
        patch_refractory_blocked = np.zeros_like(patch_signal_active, dtype=bool)
    if background_ba_on_active is None:
        background_ba_on_active = background_ba_active
    if background_ba_off_active is None:
        background_ba_off_active = np.zeros_like(background_ba_active, dtype=bool)

    patch_signal_fraction = float(np.mean(patch_signal_active))
    patch_on_fraction = float(np.mean(patch_on_active))
    patch_off_fraction = float(np.mean(patch_off_active))
    patch_refractory_blocked_fraction = float(np.mean(patch_refractory_blocked))
    patch_ba_fraction = float(np.mean(patch_ba_active))
    patch_activated = np.logical_or(patch_signal_active, patch_ba_active)
    patch_activated_fraction = float(np.mean(patch_activated))
    patch_unresponsive_fraction = max(1.0 - patch_activated_fraction, 0.0)
    background_ba_on_fraction = float(np.mean(background_ba_on_active))
    background_ba_off_fraction = float(np.mean(background_ba_off_active))
    background_false_activation_fraction = float(np.mean(background_ba_active))

    # Monotonic detectability proxy: cumulative ON responders / ON-nonresponders.
    on_unresponsive_fraction = max(1.0 - patch_on_fraction, 0.0)
    detectability_ratio = patch_on_fraction / (on_unresponsive_fraction + eps)

    # Legacy occupancy-based ratio (can be non-monotonic around OFF transition).
    active_state_detectability_ratio = patch_activated_fraction / (
        patch_unresponsive_fraction + eps
    )

    # Additional SNR-like ratio that highlights long-time BA degradation.
    patch_to_background_ratio = patch_activated_fraction / (
        background_false_activation_fraction + eps
    )
    # Backward-compatible alias.
    background_limited_ratio = patch_to_background_ratio

    # BA-corrected fraction of patch response.
    baseline_corrected_response = max(patch_activated_fraction - patch_ba_fraction, 0.0)
    finite_on = np.array([], dtype=float) if on_times_us is None else on_times_us[np.isfinite(on_times_us)]
    finite_off = np.array([], dtype=float) if off_times_us is None else off_times_us[np.isfinite(off_times_us)]
    on_latency_mean_us = float(np.mean(finite_on)) if finite_on.size else np.nan
    on_latency_std_us = float(np.std(finite_on)) if finite_on.size else np.nan
    off_latency_mean_us = float(np.mean(finite_off)) if finite_off.size else np.nan
    off_latency_std_us = float(np.std(finite_off)) if finite_off.size else np.nan
    on_off_asymmetry_index = (patch_on_fraction - patch_off_fraction) / (
        patch_on_fraction + patch_off_fraction + eps
    )

    return DetectabilityMetrics(
        integration_time_us=integration_time_us,
        patch_signal_fraction=patch_signal_fraction,
        patch_on_fraction=patch_on_fraction,
        patch_off_fraction=patch_off_fraction,
        patch_refractory_blocked_fraction=patch_refractory_blocked_fraction,
        patch_ba_fraction=patch_ba_fraction,
        patch_activated_fraction=patch_activated_fraction,
        patch_unresponsive_fraction=patch_unresponsive_fraction,
        background_ba_on_fraction=background_ba_on_fraction,
        background_ba_off_fraction=background_ba_off_fraction,
        background_false_activation_fraction=background_false_activation_fraction,
        detectability_ratio=detectability_ratio,
        active_state_detectability_ratio=active_state_detectability_ratio,
        patch_to_background_ratio=patch_to_background_ratio,
        background_limited_ratio=background_limited_ratio,
        baseline_corrected_response=baseline_corrected_response,
        on_latency_mean_us=on_latency_mean_us,
        on_latency_std_us=on_latency_std_us,
        off_latency_mean_us=off_latency_mean_us,
        off_latency_std_us=off_latency_std_us,
        on_off_asymmetry_index=on_off_asymmetry_index,
    )
