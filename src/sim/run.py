"""CLI entrypoint for DVS detectability simulation."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml

from .model import LatencyConfig, NoiseConfig, SensorConfig
from .protocol import (
    ProtocolConfig,
    run_protocol,
    simulate_activation_frames,
    simulate_event_stream,
)


def _load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _build_configs(raw: dict, seed_override: int | None, repeats_override: int | None):
    sensor_cfg = SensorConfig(**raw["sensor"])
    latency_cfg = LatencyConfig(**raw["latency"])
    noise_cfg = NoiseConfig(**raw["noise"])

    protocol_raw = dict(raw["protocol"])
    if seed_override is not None:
        protocol_raw["seed"] = seed_override
    if repeats_override is not None:
        protocol_raw["repeats"] = repeats_override
    protocol_cfg = ProtocolConfig(**protocol_raw)
    return sensor_cfg, latency_cfg, noise_cfg, protocol_cfg


def _save_plots(summary_df, output_dir: Path) -> None:
    x = summary_df["integration_time_us"].to_numpy()
    x_ms = x * 1e-3

    plt.figure(figsize=(8, 5))
    plt.plot(x_ms, summary_df["patch_activated_fraction"], marker="o")
    plt.xlabel("Integration time (ms)")
    plt.ylabel("Activated patch fraction")
    plt.title("Patch Activation vs Integration Time")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "patch_activation_vs_time.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(x_ms, summary_df["on_latency_mean_us"], marker="o", label="ON mean latency (us)")
    plt.plot(
        x_ms,
        summary_df["off_latency_mean_us"],
        marker="o",
        label="OFF mean latency (us)",
    )
    plt.xscale("log")
    plt.xlabel("Integration time (ms)")
    plt.ylabel("Latency (us)")
    plt.title("Signal Latency Means vs Integration Time")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "latency_means_vs_time.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(
        x_ms,
        summary_df["on_off_asymmetry_index"],
        marker="o",
    )
    plt.xscale("log")
    plt.xlabel("Integration time (ms)")
    plt.ylabel("Asymmetry index")
    plt.title("ON/OFF Asymmetry Index vs Integration Time")
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "on_off_asymmetry_vs_time.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(x_ms, summary_df["background_false_activation_fraction"], marker="o")
    plt.plot(
        x_ms,
        summary_df["background_ba_on_fraction"],
        marker="o",
        linestyle="--",
        label="Background BA ON",
    )
    plt.plot(
        x_ms,
        summary_df["background_ba_off_fraction"],
        marker="o",
        linestyle="--",
        label="Background BA OFF",
    )
    plt.xlabel("Integration time (ms)")
    plt.ylabel("Background false-activation fraction")
    plt.title("Background Activity vs Integration Time")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "background_activation_vs_time.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(
        x_ms,
        summary_df["detectability_ratio"],
        marker="o",
        label="Cumulative ON detectability",
    )
    plt.plot(
        x_ms,
        summary_df["active_state_detectability_ratio"],
        marker="o",
        linestyle="--",
        label="Active-state detectability (legacy)",
    )
    plt.xscale("log")
    plt.xlabel("Integration time (ms)")
    plt.ylabel("Ratio")
    plt.title("Patch Detectability Ratios vs Integration Time")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "detectability_ratios_vs_time.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(
        x_ms,
        summary_df["patch_to_background_ratio"],
        marker="o",
    )
    plt.xscale("log")
    plt.xlabel("Integration time (ms)")
    plt.ylabel("Patch/Background ratio")
    plt.title("Patch vs Background Ratio vs Integration Time")
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "patch_background_ratio_vs_time.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(x_ms, summary_df["patch_on_fraction"], marker="o", label="ON fraction")
    plt.plot(x_ms, summary_df["patch_off_fraction"], marker="o", label="OFF fraction")
    plt.plot(
        x_ms,
        summary_df["patch_refractory_blocked_fraction"],
        marker="o",
        label="Refractory-blocked fraction",
    )
    plt.xscale("log")
    plt.xlabel("Integration time (ms)")
    plt.ylabel("Fraction")
    plt.title("Step ON/OFF and Refractory Fractions")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "step_refractory_vs_time.png", dpi=160)
    plt.close()


def _save_activation_sequence(
    sensor_cfg: SensorConfig,
    latency_cfg: LatencyConfig,
    noise_cfg: NoiseConfig,
    protocol_cfg: ProtocolConfig,
    output_dir: Path,
) -> None:
    frames_dir = output_dir / "activation_sequence"
    frames_dir.mkdir(parents=True, exist_ok=True)
    frames = simulate_activation_frames(
        sensor_cfg=sensor_cfg,
        latency_cfg=latency_cfg,
        noise_cfg=noise_cfg,
        integration_times_us=protocol_cfg.integration_times_us,
        step_off_time_us=protocol_cfg.step_off_time_us,
        stimulus_rise_time_us=protocol_cfg.stimulus_rise_time_us,
        stimulus_fall_time_us=protocol_cfg.stimulus_fall_time_us,
        optical_blur_sigma_px=protocol_cfg.optical_blur_sigma_px,
        refractory_period_us=protocol_cfg.refractory_period_us,
        seed=protocol_cfg.seed,
    )
    for idx, (t_us, frame) in enumerate(frames):
        plt.figure(figsize=(6, 4.5))
        plt.imshow(frame, cmap="viridis", vmin=0, vmax=2, interpolation="nearest")
        plt.title(f"Activation map at T={t_us:.1f} us (0=silent,1=ON-like,2=OFF-like)")
        plt.axis("off")
        plt.tight_layout()
        filename = f"frame_{idx:03d}_T{int(round(t_us)):06d}us.png"
        plt.savefig(frames_dir / filename, dpi=150)
        plt.close()


def _save_blur_nonresponder_sweep(
    sensor_cfg: SensorConfig,
    latency_cfg: LatencyConfig,
    protocol_cfg: ProtocolConfig,
    output_dir: Path,
) -> None:
    """Sweep optical blur sigma and report threshold-limited non-responder fraction."""
    sweep_sigmas = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0], dtype=float)
    eval_time_us = max(protocol_cfg.integration_times_us)
    rows: list[dict] = []

    for sigma in sweep_sigmas:
        sweep_protocol = replace(
            protocol_cfg,
            integration_times_us=(eval_time_us,),
            optical_blur_sigma_px=float(sigma),
            # Keep OFF transition out of the evaluation window.
            step_off_time_us=max(protocol_cfg.step_off_time_us, eval_time_us * 10.0),
        )
        # Isolate threshold-limited non-responders by removing BA.
        _, summary_df = run_protocol(
            sensor_cfg=sensor_cfg,
            latency_cfg=latency_cfg,
            noise_cfg=NoiseConfig(ba_on_rate_hz=0.0, ba_off_rate_hz=0.0),
            protocol_cfg=sweep_protocol,
        )
        on_fraction = float(summary_df["patch_on_fraction"].iloc[0])
        rows.append(
            {
                "optical_blur_sigma_px": float(sigma),
                "evaluation_time_us": float(eval_time_us),
                "patch_on_fraction": on_fraction,
                "threshold_limited_nonresponder_fraction": max(1.0 - on_fraction, 0.0),
            }
        )

    csv_path = output_dir / "blur_nonresponder_sweep.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    plt.figure(figsize=(8, 5))
    plt.plot(
        [row["optical_blur_sigma_px"] for row in rows],
        [row["threshold_limited_nonresponder_fraction"] for row in rows],
        marker="o",
    )
    plt.xlabel("Optical blur sigma (px)")
    plt.ylabel("Threshold-limited non-responder fraction")
    plt.title("Non-responders vs Optical Blur")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "blur_nonresponder_sweep.png", dpi=160)
    plt.close()


def _save_event_stream_artifacts(
    sensor_cfg: SensorConfig,
    latency_cfg: LatencyConfig,
    noise_cfg: NoiseConfig,
    protocol_cfg: ProtocolConfig,
    output_dir: Path,
) -> None:
    events_df = simulate_event_stream(
        sensor_cfg=sensor_cfg,
        latency_cfg=latency_cfg,
        noise_cfg=noise_cfg,
        protocol_cfg=protocol_cfg,
    )
    events_df.to_csv(output_dir / "events.csv", index=False)

    x_us = np.asarray(protocol_cfg.integration_times_us, dtype=float)
    cumulative_on = []
    cumulative_off = []
    recent_window_us = min(1000.0, float(max(x_us)))
    recent_on = []
    recent_off = []
    for t_us in x_us:
        cumulative_on.append(
            int(((events_df["t_us"] <= t_us) & (events_df["polarity"] == 1)).sum())
        )
        cumulative_off.append(
            int(((events_df["t_us"] <= t_us) & (events_df["polarity"] == -1)).sum())
        )
        lo = max(t_us - recent_window_us, 0.0)
        mask_window = (events_df["t_us"] >= lo) & (events_df["t_us"] <= t_us)
        recent_on.append(int((mask_window & (events_df["polarity"] == 1)).sum()))
        recent_off.append(int((mask_window & (events_df["polarity"] == -1)).sum()))

    x_ms = x_us * 1e-3
    plt.figure(figsize=(8, 5))
    plt.plot(x_ms, cumulative_on, marker="o", label="Cumulative ON events")
    plt.plot(x_ms, cumulative_off, marker="o", label="Cumulative OFF events")
    plt.xscale("log")
    plt.xlabel("Integration time (ms)")
    plt.ylabel("Event count")
    plt.title("Cumulative Polarity Events vs Integration Time")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "event_polarity_counts_vs_time.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(x_ms, recent_on, marker="o", label="Recent-window ON events")
    plt.plot(x_ms, recent_off, marker="o", label="Recent-window OFF events")
    plt.xscale("log")
    plt.xlabel("Integration time (ms)")
    plt.ylabel(f"Event count in last {int(recent_window_us)} us")
    plt.title("Recent-Window Polarity Events vs Integration Time")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "event_recent_window_counts_vs_time.png", dpi=160)
    plt.close()


def _default_times_us() -> list[float]:
    return np.geomspace(2.0, 50_000.0, num=32).tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DVS detectability simulation.")
    parser.add_argument(
        "--config",
        default="config/default.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--output-dir",
        default="results",
        help="Directory to write CSV and figures.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Override config seed.")
    parser.add_argument(
        "--repeats", type=int, default=None, help="Override config repeats."
    )
    args = parser.parse_args()

    cfg_path = Path(args.config)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw = _load_config(cfg_path)
    if "protocol" in raw and "integration_times_us" not in raw["protocol"]:
        raw["protocol"]["integration_times_us"] = _default_times_us()
    sensor_cfg, latency_cfg, noise_cfg, protocol_cfg = _build_configs(
        raw, seed_override=args.seed, repeats_override=args.repeats
    )

    detailed_df, summary_df = run_protocol(
        sensor_cfg=sensor_cfg,
        latency_cfg=latency_cfg,
        noise_cfg=noise_cfg,
        protocol_cfg=protocol_cfg,
    )

    detailed_df.to_csv(output_dir / "detailed_metrics.csv", index=False)
    summary_df.to_csv(output_dir / "summary_metrics.csv", index=False)
    _save_plots(summary_df=summary_df, output_dir=output_dir)
    _save_activation_sequence(
        sensor_cfg=sensor_cfg,
        latency_cfg=latency_cfg,
        noise_cfg=noise_cfg,
        protocol_cfg=protocol_cfg,
        output_dir=output_dir,
    )
    _save_blur_nonresponder_sweep(
        sensor_cfg=sensor_cfg,
        latency_cfg=latency_cfg,
        protocol_cfg=protocol_cfg,
        output_dir=output_dir,
    )
    _save_event_stream_artifacts(
        sensor_cfg=sensor_cfg,
        latency_cfg=latency_cfg,
        noise_cfg=noise_cfg,
        protocol_cfg=protocol_cfg,
        output_dir=output_dir,
    )
    print(f"Wrote outputs to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
