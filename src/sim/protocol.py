"""Protocol orchestration for integration-time sweep simulation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from .metrics import compute_metrics
from .model import (
    LatencyConfig,
    NoiseConfig,
    PixelParameterMap,
    SensorConfig,
    make_patch_and_background_masks,
    sample_ba_activation,
    sample_pixel_parameter_map,
    sample_patch_step_response_times_us,
    sample_stateful_step_events,
)


@dataclass(frozen=True)
class ProtocolConfig:
    integration_times_us: tuple[float, ...]
    repeats: int = 50
    seed: int = 7
    step_off_time_us: float = 500.0
    stimulus_rise_time_us: float = 50.0
    stimulus_fall_time_us: float = 50.0
    optical_blur_sigma_px: float = 1.0
    refractory_period_us: float = 120.0
    resample_each_repeat: bool = False
    event_model: str = "first_event"
    adaptation_tau_us: float = 0.0


def _to_integration_tuple(values: Iterable[float]) -> tuple[float, ...]:
    times = tuple(float(v) for v in values)
    if not times:
        raise ValueError("integration_times_us must be non-empty")
    if any(v < 0 for v in times):
        raise ValueError("integration times must be non-negative")
    return times


def run_protocol(
    sensor_cfg: SensorConfig,
    latency_cfg: LatencyConfig,
    noise_cfg: NoiseConfig,
    protocol_cfg: ProtocolConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run Monte Carlo sweep and return detailed + aggregated results."""
    integration_times_us = _to_integration_tuple(protocol_cfg.integration_times_us)
    if protocol_cfg.repeats <= 0:
        raise ValueError("repeats must be positive")
    if protocol_cfg.event_model not in {"first_event", "stateful"}:
        raise ValueError("event_model must be 'first_event' or 'stateful'")

    patch_mask, background_mask = make_patch_and_background_masks(
        width=sensor_cfg.width,
        height=sensor_cfg.height,
        patch_size=sensor_cfg.patch_size,
    )
    n_patch = int(np.count_nonzero(patch_mask))
    n_background = int(np.count_nonzero(background_mask))
    rng = np.random.default_rng(protocol_cfg.seed)
    on_contrast_map = _blurred_patch_contrast_map(
        patch_mask=patch_mask,
        base_contrast=latency_cfg.contrast,
        sigma_px=protocol_cfg.optical_blur_sigma_px,
    )
    on_contrast_patch = on_contrast_map[patch_mask]
    off_contrast_patch = on_contrast_patch.copy()

    rows: list[dict] = []
    pixel_map: PixelParameterMap | None = sample_pixel_parameter_map(
        rng=rng, n_pixels=n_patch, sensor_cfg=sensor_cfg, noise_cfg=noise_cfg
    )
    for repeat_idx in range(protocol_cfg.repeats):
        if protocol_cfg.resample_each_repeat:
            pixel_map = sample_pixel_parameter_map(
                rng=rng, n_pixels=n_patch, sensor_cfg=sensor_cfg, noise_cfg=noise_cfg
            )
        assert pixel_map is not None
        if protocol_cfg.event_model == "stateful":
            refractory_by_pixel = (
                protocol_cfg.refractory_period_us * pixel_map.refractory_periods_us
            )
            on_events, off_events = sample_stateful_step_events(
                on_contrast_by_pixel=on_contrast_patch,
                off_contrast_by_pixel=off_contrast_patch,
                on_thresholds=pixel_map.on_thresholds,
                off_thresholds=pixel_map.off_thresholds,
                step_off_time_us=protocol_cfg.step_off_time_us,
                rise_time_us=protocol_cfg.stimulus_rise_time_us,
                fall_time_us=protocol_cfg.stimulus_fall_time_us,
                refractory_by_pixel_us=refractory_by_pixel,
                max_time_us=float(max(integration_times_us)),
                adaptation_tau_us=protocol_cfg.adaptation_tau_us,
            )
            on_times_us = np.array(
                [evt[0] if evt.size else np.inf for evt in on_events], dtype=float
            )
            off_times_us = np.array(
                [evt[0] if evt.size else np.inf for evt in off_events], dtype=float
            )
            refractory_blocked = np.zeros(n_patch, dtype=bool)
            on_times_us[pixel_map.dead_mask] = np.inf
            off_times_us[pixel_map.dead_mask] = np.inf
        else:
            on_times_us, off_times_us, refractory_blocked = sample_patch_step_response_times_us(
                rng=rng,
                on_contrast_by_pixel=on_contrast_patch,
                off_contrast_by_pixel=off_contrast_patch,
                sensor_cfg=sensor_cfg,
                latency_cfg=latency_cfg,
                step_off_time_us=protocol_cfg.step_off_time_us,
                rise_time_us=protocol_cfg.stimulus_rise_time_us,
                fall_time_us=protocol_cfg.stimulus_fall_time_us,
                refractory_period_us=protocol_cfg.refractory_period_us,
                pixel_map=pixel_map,
            )
        prev_patch_ba = np.zeros(n_patch, dtype=bool)
        prev_bg_on = np.zeros(n_background, dtype=bool)
        prev_bg_off = np.zeros(n_background, dtype=bool)

        for t_us in integration_times_us:
            patch_on_active = on_times_us <= t_us
            patch_off_active = off_times_us <= t_us
            # Signal state: listening -> ON-active -> listening (after OFF).
            patch_signal_active = np.logical_and(patch_on_active, ~patch_off_active)
            patch_ba_active = sample_ba_activation(
                rng=rng,
                n_pixels=n_patch,
                rate_hz=(
                    noise_cfg.ba_on_rate_hz + noise_cfg.ba_off_rate_hz
                )
                * (latency_cfg.illuminance ** noise_cfg.ba_illumination_exponent),
                integration_time_us=t_us,
                per_pixel_scale=pixel_map.ba_rate_scale,
                prev_state=prev_patch_ba,
                temporal_corr=noise_cfg.ba_temporal_corr,
            )
            patch_ba_active = np.logical_or(patch_ba_active, pixel_map.hot_mask)
            background_ba_on_active = sample_ba_activation(
                rng=rng,
                n_pixels=n_background,
                rate_hz=noise_cfg.ba_on_rate_hz
                * (latency_cfg.illuminance ** noise_cfg.ba_illumination_exponent),
                integration_time_us=t_us,
                prev_state=prev_bg_on,
                temporal_corr=noise_cfg.ba_temporal_corr,
            )
            background_ba_off_active = sample_ba_activation(
                rng=rng,
                n_pixels=n_background,
                rate_hz=noise_cfg.ba_off_rate_hz
                * (latency_cfg.illuminance ** noise_cfg.ba_illumination_exponent),
                integration_time_us=t_us,
                prev_state=prev_bg_off,
                temporal_corr=noise_cfg.ba_temporal_corr,
            )
            background_ba_active = np.logical_or(
                background_ba_on_active, background_ba_off_active
            )
            refractory_blocked_visible = np.logical_and(
                refractory_blocked,
                t_us >= protocol_cfg.step_off_time_us,
            )

            m = compute_metrics(
                integration_time_us=t_us,
                patch_signal_active=patch_signal_active,
                patch_ba_active=patch_ba_active,
                background_ba_active=background_ba_active,
                background_ba_on_active=background_ba_on_active,
                background_ba_off_active=background_ba_off_active,
                patch_on_active=patch_on_active,
                patch_off_active=patch_off_active,
                patch_refractory_blocked=refractory_blocked_visible,
                on_times_us=on_times_us,
                off_times_us=off_times_us,
            )
            row = m.to_dict()
            row["repeat"] = repeat_idx
            rows.append(row)
            prev_patch_ba = patch_ba_active
            prev_bg_on = background_ba_on_active
            prev_bg_off = background_ba_off_active

    detailed_df = pd.DataFrame(rows).sort_values(
        by=["integration_time_us", "repeat"]
    )
    grouped = detailed_df.groupby("integration_time_us", as_index=False)
    mean_df = grouped.mean(numeric_only=True).drop(columns=["repeat"])
    std_df = grouped.std(numeric_only=True, ddof=1).add_suffix("_std")
    std_df = std_df.rename(columns={"integration_time_us_std": "integration_time_us"})
    summary_df = mean_df.merge(std_df, on="integration_time_us", how="left")
    return detailed_df, summary_df


def simulate_activation_frames(
    sensor_cfg: SensorConfig,
    latency_cfg: LatencyConfig,
    noise_cfg: NoiseConfig,
    integration_times_us: Iterable[float],
    step_off_time_us: float = 500.0,
    stimulus_rise_time_us: float = 50.0,
    stimulus_fall_time_us: float = 50.0,
    optical_blur_sigma_px: float = 1.0,
    refractory_period_us: float = 120.0,
    seed: int = 7,
) -> list[tuple[float, np.ndarray]]:
    """
    Simulate one activation image per integration time.

    Each returned frame is a binary image where 1 means the pixel produced at least
    one event (signal or BA for patch pixels, BA for background) by time T.
    """
    times = _to_integration_tuple(integration_times_us)
    patch_mask, background_mask = make_patch_and_background_masks(
        width=sensor_cfg.width,
        height=sensor_cfg.height,
        patch_size=sensor_cfg.patch_size,
    )
    n_patch = int(np.count_nonzero(patch_mask))
    n_background = int(np.count_nonzero(background_mask))
    rng = np.random.default_rng(seed)
    on_contrast_map = _blurred_patch_contrast_map(
        patch_mask=patch_mask,
        base_contrast=latency_cfg.contrast,
        sigma_px=optical_blur_sigma_px,
    )
    on_contrast_patch = on_contrast_map[patch_mask]
    off_contrast_patch = on_contrast_patch.copy()

    pixel_map = sample_pixel_parameter_map(
        rng=rng, n_pixels=n_patch, sensor_cfg=sensor_cfg, noise_cfg=noise_cfg
    )
    on_times_us, off_times_us, _ = sample_patch_step_response_times_us(
        rng=rng,
        on_contrast_by_pixel=on_contrast_patch,
        off_contrast_by_pixel=off_contrast_patch,
        sensor_cfg=sensor_cfg,
        latency_cfg=latency_cfg,
        step_off_time_us=step_off_time_us,
        rise_time_us=stimulus_rise_time_us,
        fall_time_us=stimulus_fall_time_us,
        refractory_period_us=refractory_period_us,
        pixel_map=pixel_map,
    )
    frames: list[tuple[float, np.ndarray]] = []
    sorted_times = tuple(sorted(times))
    prev_t = -np.inf
    for t_us in sorted_times:
        patch_on_active = on_times_us <= t_us
        patch_off_active = off_times_us <= t_us
        patch_signal_active = np.logical_and(patch_on_active, ~patch_off_active)
        patch_off_transition = np.logical_and(off_times_us > prev_t, off_times_us <= t_us)
        patch_ba_active = sample_ba_activation(
            rng=rng,
            n_pixels=n_patch,
            rate_hz=noise_cfg.ba_on_rate_hz + noise_cfg.ba_off_rate_hz,
            integration_time_us=t_us,
            per_pixel_scale=pixel_map.ba_rate_scale,
        )
        patch_ba_active = np.logical_or(patch_ba_active, pixel_map.hot_mask)
        background_ba_on_active = sample_ba_activation(
            rng=rng,
            n_pixels=n_background,
            rate_hz=noise_cfg.ba_on_rate_hz,
            integration_time_us=t_us,
        )
        background_ba_off_active = sample_ba_activation(
            rng=rng,
            n_pixels=n_background,
            rate_hz=noise_cfg.ba_off_rate_hz,
            integration_time_us=t_us,
        )

        frame = np.zeros((sensor_cfg.height, sensor_cfg.width), dtype=np.uint8)
        # Shared coding for both patch and background:
        # 0 silent/listening, 1 ON-like activity, 2 OFF-like transition.
        patch_state = np.zeros(n_patch, dtype=np.uint8)
        patch_state[np.logical_or(patch_signal_active, patch_ba_active)] = 1
        patch_state[patch_off_transition] = 2
        frame[patch_mask] = patch_state
        # Background uses the same color states as the patch.
        background_state = np.zeros(n_background, dtype=np.uint8)
        background_state[background_ba_on_active] = 1
        background_state[background_ba_off_active] = 2
        frame[background_mask] = background_state
        frames.append((t_us, frame))
        prev_t = t_us
    return frames


def _blurred_patch_contrast_map(
    patch_mask: np.ndarray, base_contrast: float, sigma_px: float
) -> np.ndarray:
    """Generate finite-optics contrast map using Gaussian blur."""
    if sigma_px <= 0:
        return patch_mask.astype(float) * base_contrast
    blurred = gaussian_filter(patch_mask.astype(float), sigma=sigma_px, mode="nearest")
    peak = float(np.max(blurred))
    if peak <= 0:
        return np.zeros_like(blurred, dtype=float)
    return (blurred / peak) * base_contrast


def simulate_event_stream(
    sensor_cfg: SensorConfig,
    latency_cfg: LatencyConfig,
    noise_cfg: NoiseConfig,
    protocol_cfg: ProtocolConfig,
) -> pd.DataFrame:
    """
    Simulate a polarity event stream with columns:
    t_us, x, y, polarity, source
    """
    integration_times_us = _to_integration_tuple(protocol_cfg.integration_times_us)
    max_time_us = float(max(integration_times_us))
    patch_mask, background_mask = make_patch_and_background_masks(
        width=sensor_cfg.width,
        height=sensor_cfg.height,
        patch_size=sensor_cfg.patch_size,
    )
    rng = np.random.default_rng(protocol_cfg.seed)

    on_contrast_map = _blurred_patch_contrast_map(
        patch_mask=patch_mask,
        base_contrast=latency_cfg.contrast,
        sigma_px=protocol_cfg.optical_blur_sigma_px,
    )
    on_contrast_patch = on_contrast_map[patch_mask]
    off_contrast_patch = on_contrast_patch.copy()
    pixel_map = sample_pixel_parameter_map(
        rng=rng,
        n_pixels=int(np.count_nonzero(patch_mask)),
        sensor_cfg=sensor_cfg,
        noise_cfg=noise_cfg,
    )
    if protocol_cfg.event_model == "stateful":
        on_events, off_events = sample_stateful_step_events(
            on_contrast_by_pixel=on_contrast_patch,
            off_contrast_by_pixel=off_contrast_patch,
            on_thresholds=pixel_map.on_thresholds,
            off_thresholds=pixel_map.off_thresholds,
            step_off_time_us=protocol_cfg.step_off_time_us,
            rise_time_us=protocol_cfg.stimulus_rise_time_us,
            fall_time_us=protocol_cfg.stimulus_fall_time_us,
            refractory_by_pixel_us=protocol_cfg.refractory_period_us
            * pixel_map.refractory_periods_us,
            max_time_us=max_time_us,
            adaptation_tau_us=protocol_cfg.adaptation_tau_us,
        )
        on_times_us = np.array([e[0] if e.size else np.inf for e in on_events], dtype=float)
        off_times_us = np.array([e[0] if e.size else np.inf for e in off_events], dtype=float)
    else:
        on_times_us, off_times_us, _ = sample_patch_step_response_times_us(
            rng=rng,
            on_contrast_by_pixel=on_contrast_patch,
            off_contrast_by_pixel=off_contrast_patch,
            sensor_cfg=sensor_cfg,
            latency_cfg=latency_cfg,
            step_off_time_us=protocol_cfg.step_off_time_us,
            rise_time_us=protocol_cfg.stimulus_rise_time_us,
            fall_time_us=protocol_cfg.stimulus_fall_time_us,
            refractory_period_us=protocol_cfg.refractory_period_us,
            pixel_map=pixel_map,
        )

    patch_ys, patch_xs = np.nonzero(patch_mask)
    bg_ys, bg_xs = np.nonzero(background_mask)
    rows: list[dict] = []

    valid_on = np.isfinite(on_times_us) & (on_times_us <= max_time_us)
    for x, y, t in zip(patch_xs[valid_on], patch_ys[valid_on], on_times_us[valid_on], strict=True):
        rows.append(
            {"t_us": float(t), "x": int(x), "y": int(y), "polarity": 1, "source": "signal_on"}
        )
    valid_off = np.isfinite(off_times_us) & (off_times_us <= max_time_us)
    for x, y, t in zip(
        patch_xs[valid_off], patch_ys[valid_off], off_times_us[valid_off], strict=True
    ):
        rows.append(
            {"t_us": float(t), "x": int(x), "y": int(y), "polarity": -1, "source": "signal_off"}
        )

    rows.extend(
        _sample_ba_events(
            rng=rng,
            xs=patch_xs,
            ys=patch_ys,
            max_time_us=max_time_us,
            rate_hz=noise_cfg.ba_on_rate_hz,
            per_pixel_scale=pixel_map.ba_rate_scale,
            polarity=1,
            source="ba_on_patch",
            hot_mask=pixel_map.hot_mask,
        )
    )
    rows.extend(
        _sample_ba_events(
            rng=rng,
            xs=patch_xs,
            ys=patch_ys,
            max_time_us=max_time_us,
            rate_hz=noise_cfg.ba_off_rate_hz,
            per_pixel_scale=pixel_map.ba_rate_scale,
            polarity=-1,
            source="ba_off_patch",
            hot_mask=np.zeros_like(pixel_map.hot_mask),
        )
    )
    rows.extend(
        _sample_ba_events(
            rng=rng,
            xs=bg_xs,
            ys=bg_ys,
            max_time_us=max_time_us,
            rate_hz=noise_cfg.ba_on_rate_hz,
            per_pixel_scale=None,
            polarity=1,
            source="ba_on_background",
        )
    )
    rows.extend(
        _sample_ba_events(
            rng=rng,
            xs=bg_xs,
            ys=bg_ys,
            max_time_us=max_time_us,
            rate_hz=noise_cfg.ba_off_rate_hz,
            per_pixel_scale=None,
            polarity=-1,
            source="ba_off_background",
        )
    )

    events_df = pd.DataFrame(rows)
    if events_df.empty:
        return pd.DataFrame(columns=["t_us", "x", "y", "polarity", "source"])
    return events_df.sort_values(by="t_us", ascending=True).reset_index(drop=True)


def _sample_ba_events(
    rng: np.random.Generator,
    xs: np.ndarray,
    ys: np.ndarray,
    max_time_us: float,
    rate_hz: float,
    per_pixel_scale: np.ndarray | None,
    polarity: int,
    source: str,
    hot_mask: np.ndarray | None = None,
) -> list[dict]:
    if rate_hz <= 0 or max_time_us <= 0 or xs.size == 0:
        return []
    if per_pixel_scale is None:
        per_pixel_scale = np.ones(xs.size, dtype=float)
    lam = rate_hz * np.asarray(per_pixel_scale, dtype=float) * max_time_us * 1e-6
    counts = rng.poisson(lam=lam, size=xs.size)
    if hot_mask is not None:
        counts = counts + hot_mask.astype(int)
    rows: list[dict] = []
    active_idx = np.flatnonzero(counts > 0)
    for idx in active_idx:
        times = rng.uniform(0.0, max_time_us, size=int(counts[idx]))
        for t in times:
            rows.append(
                {
                    "t_us": float(t),
                    "x": int(xs[idx]),
                    "y": int(ys[idx]),
                    "polarity": int(polarity),
                    "source": source,
                }
            )
    return rows
