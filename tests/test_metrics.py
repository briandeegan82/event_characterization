import numpy as np
import pandas as pd

from sim.metrics import compute_metrics
from sim.model import LatencyConfig, NoiseConfig, SensorConfig, poisson_activation_probability
from sim.protocol import (
    ProtocolConfig,
    run_protocol,
    simulate_activation_frames,
    simulate_event_stream,
)
from sim.calibration import build_calibration_table


def test_ratio_is_finite_when_patch_saturates():
    signal = np.ones(100, dtype=bool)
    patch_ba = np.zeros(100, dtype=bool)
    background_ba = np.zeros(500, dtype=bool)
    metrics = compute_metrics(
        integration_time_us=10_000,
        patch_signal_active=signal,
        patch_ba_active=patch_ba,
        background_ba_active=background_ba,
    )
    assert np.isfinite(metrics.detectability_ratio)
    assert metrics.detectability_ratio > 0


def test_background_activation_probability_increases_with_time():
    p_short = poisson_activation_probability(rate_hz=3.0, integration_time_us=100.0)
    p_long = poisson_activation_probability(rate_hz=3.0, integration_time_us=10_000.0)
    assert p_long > p_short > 0.0


def test_background_on_off_noise_combines_into_false_activation():
    _, summary = run_protocol(
        sensor_cfg=SensorConfig(width=80, height=60, patch_size=20),
        latency_cfg=LatencyConfig(),
        noise_cfg=NoiseConfig(ba_on_rate_hz=2.0, ba_off_rate_hz=2.0),
        protocol_cfg=ProtocolConfig(integration_times_us=(10_000,), repeats=40, seed=4),
    )
    row = summary.iloc[0]
    assert float(row["background_ba_on_fraction"]) > 0.0
    assert float(row["background_ba_off_fraction"]) > 0.0
    assert float(row["background_false_activation_fraction"]) >= max(
        float(row["background_ba_on_fraction"]),
        float(row["background_ba_off_fraction"]),
    )


def test_patch_activation_increases_with_time_under_low_noise():
    detailed, summary = run_protocol(
        sensor_cfg=SensorConfig(width=100, height=100, patch_size=20, dead_pixel_fraction=0.0),
        latency_cfg=LatencyConfig(),
        noise_cfg=NoiseConfig(ba_on_rate_hz=0.0, ba_off_rate_hz=0.0),
        protocol_cfg=ProtocolConfig(
            integration_times_us=(2, 10, 50, 200, 1000, 10000),
            repeats=30,
            seed=9,
            step_off_time_us=1_000_000,
        ),
    )
    _ = detailed
    values = summary["patch_activated_fraction"].to_numpy()
    assert np.all(np.diff(values) >= -1e-12)
    detect_values = summary["detectability_ratio"].to_numpy()
    assert np.all(np.diff(detect_values) >= -1e-12)


def test_patch_returns_to_listening_after_off_transition():
    _, summary = run_protocol(
        sensor_cfg=SensorConfig(width=100, height=100, patch_size=20, dead_pixel_fraction=0.0),
        latency_cfg=LatencyConfig(mean_latency_us=40.0, sigma_log=0.2),
        noise_cfg=NoiseConfig(ba_on_rate_hz=0.0, ba_off_rate_hz=0.0),
        protocol_cfg=ProtocolConfig(
            integration_times_us=(100, 300, 600, 1200, 3000),
            repeats=30,
            seed=13,
            step_off_time_us=400,
            refractory_period_us=10,
        ),
    )
    vals = summary.set_index("integration_time_us")["patch_activated_fraction"]
    assert vals.loc[100.0] > vals.loc[3000.0]


def test_fixed_seed_is_deterministic():
    cfg = dict(
        sensor_cfg=SensorConfig(width=64, height=64, patch_size=16),
        latency_cfg=LatencyConfig(),
        noise_cfg=NoiseConfig(),
        protocol_cfg=ProtocolConfig(
            integration_times_us=(5, 50, 500, 5000), repeats=10, seed=123
        ),
    )
    _, summary_a = run_protocol(**cfg)
    _, summary_b = run_protocol(**cfg)
    pd.testing.assert_frame_equal(summary_a, summary_b)


def test_activation_sequence_has_expected_frame_count_and_shape():
    sensor = SensorConfig(width=32, height=24, patch_size=8)
    times = (3, 30, 300)
    frames = simulate_activation_frames(
        sensor_cfg=sensor,
        latency_cfg=LatencyConfig(),
        noise_cfg=NoiseConfig(),
        integration_times_us=times,
        seed=5,
    )
    assert len(frames) == len(times)
    for (t_us, frame), expected_t in zip(frames, times, strict=True):
        assert t_us == expected_t
        assert frame.shape == (sensor.height, sensor.width)
        assert set(np.unique(frame)).issubset({0, 1, 2})


def test_refractory_blocks_off_events_with_long_refractory():
    _, summary = run_protocol(
        sensor_cfg=SensorConfig(width=80, height=80, patch_size=20, dead_pixel_fraction=0.0),
        latency_cfg=LatencyConfig(mean_latency_us=80.0, sigma_log=0.2),
        noise_cfg=NoiseConfig(ba_on_rate_hz=0.0, ba_off_rate_hz=0.0),
        protocol_cfg=ProtocolConfig(
            integration_times_us=(200, 600, 1200),
            repeats=20,
            seed=11,
            step_off_time_us=200,
            refractory_period_us=10_000,
        ),
    )
    assert float(summary["patch_off_fraction"].max()) == 0.0
    assert float(summary["patch_refractory_blocked_fraction"].max()) > 0.0


def test_optical_blur_reduces_on_fraction_for_same_threshold():
    base_sensor = SensorConfig(
        width=100,
        height=100,
        patch_size=30,
        dead_pixel_fraction=0.0,
        on_threshold_mean=0.4,
        off_threshold_mean=0.4,
        threshold_sigma_log=0.0,
    )
    base_latency = LatencyConfig(mean_latency_us=50.0, sigma_log=0.2, contrast=1.0)
    base_noise = NoiseConfig(ba_on_rate_hz=0.0, ba_off_rate_hz=0.0)

    _, summary_no_blur = run_protocol(
        sensor_cfg=base_sensor,
        latency_cfg=base_latency,
        noise_cfg=base_noise,
        protocol_cfg=ProtocolConfig(
            integration_times_us=(300,),
            repeats=20,
            seed=21,
            step_off_time_us=10_000,
            optical_blur_sigma_px=0.0,
        ),
    )
    _, summary_blur = run_protocol(
        sensor_cfg=base_sensor,
        latency_cfg=base_latency,
        noise_cfg=base_noise,
        protocol_cfg=ProtocolConfig(
            integration_times_us=(300,),
            repeats=20,
            seed=21,
            step_off_time_us=10_000,
            optical_blur_sigma_px=3.0,
        ),
    )
    assert float(summary_no_blur["patch_on_fraction"].iloc[0]) > float(
        summary_blur["patch_on_fraction"].iloc[0]
    )


def test_event_stream_contains_expected_columns_and_polarities():
    events = simulate_event_stream(
        sensor_cfg=SensorConfig(width=64, height=48, patch_size=16),
        latency_cfg=LatencyConfig(),
        noise_cfg=NoiseConfig(ba_on_rate_hz=2.0, ba_off_rate_hz=2.0),
        protocol_cfg=ProtocolConfig(integration_times_us=(1000, 5000), repeats=5, seed=6),
    )
    assert list(events.columns) == ["t_us", "x", "y", "polarity", "source"]
    assert len(events) > 0
    assert set(np.unique(events["polarity"].to_numpy())).issubset({-1, 1})


def test_persistent_pixel_map_resample_flag_changes_statistics():
    common = dict(
        sensor_cfg=SensorConfig(width=64, height=64, patch_size=16, dead_pixel_fraction=0.0),
        latency_cfg=LatencyConfig(),
        noise_cfg=NoiseConfig(ba_on_rate_hz=0.0, ba_off_rate_hz=0.0),
    )
    _, fixed_summary = run_protocol(
        **common,
        protocol_cfg=ProtocolConfig(
            integration_times_us=(30, 100, 300),
            repeats=20,
            seed=1,
            resample_each_repeat=False,
        ),
    )
    _, resampled_summary = run_protocol(
        **common,
        protocol_cfg=ProtocolConfig(
            integration_times_us=(30, 100, 300),
            repeats=20,
            seed=1,
            resample_each_repeat=True,
        ),
    )
    assert not np.allclose(
        fixed_summary["patch_on_fraction"].to_numpy(),
        resampled_summary["patch_on_fraction"].to_numpy(),
    )


def test_stateful_event_model_runs_and_produces_valid_ratios():
    _, summary = run_protocol(
        sensor_cfg=SensorConfig(width=64, height=64, patch_size=16),
        latency_cfg=LatencyConfig(contrast=1.2),
        noise_cfg=NoiseConfig(),
        protocol_cfg=ProtocolConfig(
            integration_times_us=(20, 100, 500),
            repeats=10,
            seed=3,
            event_model="stateful",
            adaptation_tau_us=50.0,
        ),
    )
    assert np.all(np.isfinite(summary["detectability_ratio"].to_numpy()))
    assert "on_latency_mean_us" in summary.columns


def test_calibration_table_contains_expected_sweeps():
    table = build_calibration_table(
        sensor_cfg=SensorConfig(width=32, height=24, patch_size=8),
        latency_cfg=LatencyConfig(),
        noise_cfg=NoiseConfig(),
        protocol_cfg=ProtocolConfig(integration_times_us=(200, 800), repeats=3, seed=9),
    )
    assert {"illumination", "contrast"}.issubset(set(table["sweep"].unique()))
    assert (table["on_latency_mean_us"] > 0).any()
