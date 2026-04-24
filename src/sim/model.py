"""Core stochastic model components for DVS detectability simulation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class SensorConfig:
    width: int
    height: int
    patch_size: int
    dead_pixel_fraction: float = 0.0
    threshold_mismatch_sigma: float = 0.15
    on_threshold_mean: float = 0.20
    off_threshold_mean: float = 0.20
    threshold_sigma_log: float = 0.25
    refractory_sigma_log: float = 0.20


@dataclass(frozen=True)
class LatencyConfig:
    min_latency_us: float = 3.0
    mean_latency_us: float = 120.0
    sigma_log: float = 0.45
    contrast: float = 1.0
    illuminance: float = 1.0
    contrast_exponent: float = 0.6
    illuminance_exponent: float = 0.35
    off_mean_scale: float = 1.0


@dataclass(frozen=True)
class NoiseConfig:
    ba_on_rate_hz: float = 1.5
    ba_off_rate_hz: float = 1.5
    hot_pixel_fraction: float = 0.0
    hot_pixel_rate_hz: float = 25.0
    ba_illumination_exponent: float = 0.25
    ba_rate_sigma_log: float = 0.35
    ba_temporal_corr: float = 0.0


@dataclass(frozen=True)
class PixelParameterMap:
    """Per-pixel persistent parameters for one patch realization."""

    on_thresholds: np.ndarray
    off_thresholds: np.ndarray
    refractory_periods_us: np.ndarray
    dead_mask: np.ndarray
    hot_mask: np.ndarray
    ba_rate_scale: np.ndarray


def make_patch_and_background_masks(
    width: int, height: int, patch_size: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Return boolean masks for centered square patch and background."""
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")
    if patch_size > width or patch_size > height:
        raise ValueError("patch_size must fit inside frame")

    patch_mask = np.zeros((height, width), dtype=bool)
    y0 = (height - patch_size) // 2
    x0 = (width - patch_size) // 2
    patch_mask[y0 : y0 + patch_size, x0 : x0 + patch_size] = True
    background_mask = ~patch_mask
    return patch_mask, background_mask


def _effective_mean_latency_us(cfg: LatencyConfig) -> float:
    contrast_scale = max(cfg.contrast, 1e-9) ** cfg.contrast_exponent
    illum_scale = max(cfg.illuminance, 1e-9) ** cfg.illuminance_exponent
    return cfg.mean_latency_us / (contrast_scale * illum_scale)


def sample_patch_latencies_us(
    rng: np.random.Generator,
    n_pixels: int,
    sensor_cfg: SensorConfig,
    latency_cfg: LatencyConfig,
) -> np.ndarray:
    """Sample first-event signal latency for patch pixels in microseconds."""
    if n_pixels <= 0:
        raise ValueError("n_pixels must be positive")

    effective_mean = max(
        _effective_mean_latency_us(latency_cfg) - latency_cfg.min_latency_us, 1e-6
    )
    mu = np.log(effective_mean) - 0.5 * (latency_cfg.sigma_log**2)
    sampled = latency_cfg.min_latency_us + rng.lognormal(
        mean=mu, sigma=latency_cfg.sigma_log, size=n_pixels
    )

    if sensor_cfg.threshold_mismatch_sigma > 0:
        mismatch = rng.lognormal(
            mean=0.0,
            sigma=sensor_cfg.threshold_mismatch_sigma,
            size=n_pixels,
        )
        sampled = sampled * mismatch

    if sensor_cfg.dead_pixel_fraction > 0:
        dead_mask = rng.random(n_pixels) < sensor_cfg.dead_pixel_fraction
        sampled[dead_mask] = np.inf

    return sampled


def sample_pixel_parameter_map(
    rng: np.random.Generator,
    n_pixels: int,
    sensor_cfg: SensorConfig,
    noise_cfg: NoiseConfig,
) -> PixelParameterMap:
    """Sample per-pixel parameters that can be reused across repeats."""
    if n_pixels <= 0:
        raise ValueError("n_pixels must be positive")

    on_thresholds = sensor_cfg.on_threshold_mean * rng.lognormal(
        mean=0.0, sigma=sensor_cfg.threshold_sigma_log, size=n_pixels
    )
    off_thresholds = sensor_cfg.off_threshold_mean * rng.lognormal(
        mean=0.0, sigma=sensor_cfg.threshold_sigma_log, size=n_pixels
    )
    if sensor_cfg.threshold_mismatch_sigma > 0:
        mismatch = rng.lognormal(
            mean=0.0, sigma=sensor_cfg.threshold_mismatch_sigma, size=n_pixels
        )
        on_thresholds = on_thresholds * mismatch
        off_thresholds = off_thresholds * mismatch

    dead_mask = rng.random(n_pixels) < sensor_cfg.dead_pixel_fraction
    hot_mask = rng.random(n_pixels) < noise_cfg.hot_pixel_fraction

    refractory_periods_us = np.ones(n_pixels, dtype=float)
    if sensor_cfg.refractory_sigma_log > 0:
        refractory_periods_us *= rng.lognormal(
            mean=0.0, sigma=sensor_cfg.refractory_sigma_log, size=n_pixels
        )
    ba_rate_scale = np.ones(n_pixels, dtype=float)
    if noise_cfg.ba_rate_sigma_log > 0:
        ba_rate_scale *= rng.lognormal(
            mean=0.0, sigma=noise_cfg.ba_rate_sigma_log, size=n_pixels
        )
    return PixelParameterMap(
        on_thresholds=on_thresholds,
        off_thresholds=off_thresholds,
        refractory_periods_us=refractory_periods_us,
        dead_mask=dead_mask,
        hot_mask=hot_mask,
        ba_rate_scale=ba_rate_scale,
    )


def sample_patch_step_response_times_us(
    rng: np.random.Generator,
    on_contrast_by_pixel: np.ndarray,
    off_contrast_by_pixel: np.ndarray,
    sensor_cfg: SensorConfig,
    latency_cfg: LatencyConfig,
    step_off_time_us: float,
    rise_time_us: float,
    fall_time_us: float,
    refractory_period_us: float,
    pixel_map: PixelParameterMap | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sample ON and OFF event times for a step ON/OFF stimulus.

    Returns:
      - on_times_us: ON event times (inf for dead pixels)
      - off_times_us: OFF event times after refractory clipping (inf if blocked/missing)
      - off_blocked_by_refractory: True when OFF candidate was suppressed
    """
    if on_contrast_by_pixel.shape != off_contrast_by_pixel.shape:
        raise ValueError("on/off contrast arrays must have matching shape")
    n_pixels = int(on_contrast_by_pixel.size)
    if n_pixels <= 0:
        raise ValueError("contrast arrays must be non-empty")
    if step_off_time_us < 0:
        raise ValueError("step_off_time_us must be non-negative")
    if rise_time_us <= 0 or fall_time_us <= 0:
        raise ValueError("rise_time_us and fall_time_us must be positive")
    if refractory_period_us < 0:
        raise ValueError("refractory_period_us must be non-negative")

    on_intrinsic_us = sample_patch_latencies_us(
        rng=rng,
        n_pixels=n_pixels,
        sensor_cfg=sensor_cfg,
        latency_cfg=latency_cfg,
    )
    if pixel_map is None:
        on_thresholds = sensor_cfg.on_threshold_mean * rng.lognormal(
            mean=0.0, sigma=sensor_cfg.threshold_sigma_log, size=n_pixels
        )
        if sensor_cfg.threshold_mismatch_sigma > 0:
            on_thresholds *= rng.lognormal(
                mean=0.0, sigma=sensor_cfg.threshold_mismatch_sigma, size=n_pixels
            )
    else:
        on_thresholds = pixel_map.on_thresholds

    # First-order step response crossing delay for finite rise.
    on_crossing_delay_us = np.full(n_pixels, np.inf, dtype=float)
    valid_on = on_contrast_by_pixel > on_thresholds
    ratio_on = np.zeros(n_pixels, dtype=float)
    ratio_on[valid_on] = on_thresholds[valid_on] / on_contrast_by_pixel[valid_on]
    on_crossing_delay_us[valid_on] = -rise_time_us * np.log(1.0 - ratio_on[valid_on])
    on_times_us = on_intrinsic_us + on_crossing_delay_us

    off_cfg = LatencyConfig(
        min_latency_us=latency_cfg.min_latency_us,
        mean_latency_us=max(latency_cfg.mean_latency_us * latency_cfg.off_mean_scale, 1e-9),
        sigma_log=latency_cfg.sigma_log,
        contrast=latency_cfg.contrast,
        illuminance=latency_cfg.illuminance,
        contrast_exponent=latency_cfg.contrast_exponent,
        illuminance_exponent=latency_cfg.illuminance_exponent,
        off_mean_scale=latency_cfg.off_mean_scale,
    )
    off_intrinsic_us = sample_patch_latencies_us(
        rng=rng,
        n_pixels=n_pixels,
        sensor_cfg=sensor_cfg,
        latency_cfg=off_cfg,
    )
    if pixel_map is None:
        off_thresholds = sensor_cfg.off_threshold_mean * rng.lognormal(
            mean=0.0, sigma=sensor_cfg.threshold_sigma_log, size=n_pixels
        )
        if sensor_cfg.threshold_mismatch_sigma > 0:
            off_thresholds *= rng.lognormal(
                mean=0.0, sigma=sensor_cfg.threshold_mismatch_sigma, size=n_pixels
            )
    else:
        off_thresholds = pixel_map.off_thresholds
    off_crossing_delay_us = np.full(n_pixels, np.inf, dtype=float)
    valid_off = off_contrast_by_pixel > off_thresholds
    ratio_off = np.zeros(n_pixels, dtype=float)
    ratio_off[valid_off] = off_thresholds[valid_off] / off_contrast_by_pixel[valid_off]
    off_crossing_delay_us[valid_off] = -fall_time_us * np.log(1.0 - ratio_off[valid_off])
    off_candidate_times_us = step_off_time_us + off_intrinsic_us + off_crossing_delay_us

    refractory_by_pixel_us = np.full(n_pixels, refractory_period_us, dtype=float)
    if pixel_map is None:
        if sensor_cfg.refractory_sigma_log > 0 and refractory_period_us > 0:
            refractory_by_pixel_us *= rng.lognormal(
                mean=0.0, sigma=sensor_cfg.refractory_sigma_log, size=n_pixels
            )
    else:
        refractory_by_pixel_us *= pixel_map.refractory_periods_us

    # OFF event is suppressed if pixel is still in refractory after ON firing.
    delta_us = np.full(n_pixels, np.inf, dtype=float)
    finite_mask = np.isfinite(off_candidate_times_us) & np.isfinite(on_times_us)
    delta_us[finite_mask] = off_candidate_times_us[finite_mask] - on_times_us[finite_mask]
    refractory_blocked = delta_us < refractory_by_pixel_us
    off_times_us = off_candidate_times_us.copy()
    off_times_us[refractory_blocked] = np.inf
    if pixel_map is not None:
        on_times_us[pixel_map.dead_mask] = np.inf
        off_times_us[pixel_map.dead_mask] = np.inf
    return on_times_us, off_times_us, refractory_blocked


def sample_stateful_step_events(
    on_contrast_by_pixel: np.ndarray,
    off_contrast_by_pixel: np.ndarray,
    on_thresholds: np.ndarray,
    off_thresholds: np.ndarray,
    step_off_time_us: float,
    rise_time_us: float,
    fall_time_us: float,
    refractory_by_pixel_us: np.ndarray,
    max_time_us: float,
    adaptation_tau_us: float = 0.0,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    Stateful threshold-crossing model in log-contrast space.

    Returns per-pixel lists of ON and OFF event times.
    """
    n_pixels = int(on_contrast_by_pixel.size)
    on_events: list[np.ndarray] = []
    off_events: list[np.ndarray] = []
    for idx in range(n_pixels):
        c_on = float(on_contrast_by_pixel[idx])
        c_off = float(off_contrast_by_pixel[idx])
        th_on = max(float(on_thresholds[idx]), 1e-9)
        th_off = max(float(off_thresholds[idx]), 1e-9)
        refractory_us = max(float(refractory_by_pixel_us[idx]), 0.0)
        if c_on <= 0 or max_time_us <= 0:
            on_events.append(np.array([], dtype=float))
            off_events.append(np.array([], dtype=float))
            continue

        on_count = int(np.floor(c_on / th_on))
        # Place crossings across the finite stimulus edge.
        if on_count > 0:
            target_levels = np.linspace(th_on, on_count * th_on, num=on_count)
            ratios = np.clip(target_levels / max(c_on, 1e-9), 1e-9, 1.0 - 1e-9)
            on_times = -rise_time_us * np.log(1.0 - ratios)
            on_times = on_times[on_times <= max_time_us]
        else:
            on_times = np.array([], dtype=float)

        off_count = int(np.floor(c_off / th_off))
        if off_count > 0 and step_off_time_us < max_time_us:
            target_levels = np.linspace(th_off, off_count * th_off, num=off_count)
            ratios = np.clip(target_levels / max(c_off, 1e-9), 1e-9, 1.0 - 1e-9)
            off_times = step_off_time_us - fall_time_us * np.log(1.0 - ratios)
            off_times = off_times[off_times <= max_time_us]
        else:
            off_times = np.array([], dtype=float)

        if refractory_us > 0 and on_times.size and off_times.size:
            kept_off: list[float] = []
            for t_off in off_times:
                prev_on = on_times[on_times <= t_off]
                if prev_on.size == 0 or (t_off - float(prev_on[-1])) >= refractory_us:
                    kept_off.append(float(t_off))
            off_times = np.asarray(kept_off, dtype=float)

        # Optional adaptation: progressively reduce burst density.
        if adaptation_tau_us > 0 and on_times.size > 1:
            keep = np.ones(on_times.shape, dtype=bool)
            for k in range(1, on_times.size):
                dt = float(on_times[k] - on_times[k - 1])
                if dt < adaptation_tau_us * 0.1:
                    keep[k] = False
            on_times = on_times[keep]

        on_events.append(on_times)
        off_events.append(off_times)
    return on_events, off_events


def poisson_activation_probability(rate_hz: float, integration_time_us: float) -> float:
    """Probability of >=1 Poisson event within integration window."""
    if rate_hz < 0:
        raise ValueError("rate_hz must be non-negative")
    if integration_time_us < 0:
        raise ValueError("integration_time_us must be non-negative")
    return 1.0 - float(np.exp(-rate_hz * integration_time_us * 1e-6))


def sample_ba_activation(
    rng: np.random.Generator,
    n_pixels: int,
    rate_hz: float,
    integration_time_us: float,
    per_pixel_scale: np.ndarray | None = None,
    prev_state: np.ndarray | None = None,
    temporal_corr: float = 0.0,
) -> np.ndarray:
    """Sample boolean per-pixel BA activation in a time window."""
    if per_pixel_scale is None:
        per_pixel_scale = np.ones(n_pixels, dtype=float)
    base = rate_hz * np.asarray(per_pixel_scale, dtype=float)
    p = 1.0 - np.exp(-base * integration_time_us * 1e-6)
    sampled = rng.random(n_pixels) < p
    if prev_state is not None and temporal_corr > 0:
        alpha = float(np.clip(temporal_corr, 0.0, 1.0))
        keep_prev = rng.random(n_pixels) < alpha
        sampled = np.where(keep_prev, prev_state.astype(bool), sampled)
    return sampled
