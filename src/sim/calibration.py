"""Calibration utilities for physics-facing model checks."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from .model import LatencyConfig, NoiseConfig, SensorConfig
from .protocol import ProtocolConfig, run_protocol


def _load_config(path: Path) -> tuple[SensorConfig, LatencyConfig, NoiseConfig, ProtocolConfig]:
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return (
        SensorConfig(**raw["sensor"]),
        LatencyConfig(**raw["latency"]),
        NoiseConfig(**raw["noise"]),
        ProtocolConfig(**raw["protocol"]),
    )


def build_calibration_table(
    sensor_cfg: SensorConfig,
    latency_cfg: LatencyConfig,
    noise_cfg: NoiseConfig,
    protocol_cfg: ProtocolConfig,
) -> pd.DataFrame:
    rows: list[dict] = []
    for illum in (0.2, 0.5, 1.0, 2.0, 5.0):
        l_cfg = LatencyConfig(**{**latency_cfg.__dict__, "illuminance": illum})
        _, summary = run_protocol(sensor_cfg, l_cfg, noise_cfg, protocol_cfg)
        rows.append(
            {
                "sweep": "illumination",
                "value": illum,
                "on_latency_mean_us": float(summary["on_latency_mean_us"].iloc[-1]),
                "background_false_activation_fraction": float(
                    summary["background_false_activation_fraction"].iloc[-1]
                ),
                "reference_trend": "latency_decreases_with_illumination",
            }
        )
    for contrast in (0.15, 0.25, 0.5, 1.0, 1.5):
        l_cfg = LatencyConfig(**{**latency_cfg.__dict__, "contrast": contrast})
        _, summary = run_protocol(sensor_cfg, l_cfg, noise_cfg, protocol_cfg)
        rows.append(
            {
                "sweep": "contrast",
                "value": contrast,
                "on_latency_mean_us": float(summary["on_latency_mean_us"].iloc[-1]),
                "background_false_activation_fraction": float(
                    summary["background_false_activation_fraction"].iloc[-1]
                ),
                "reference_trend": "latency_decreases_with_contrast",
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run event-model calibration sweeps.")
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--output", default="results/calibration_reference_comparison.csv")
    args = parser.parse_args()
    sensor_cfg, latency_cfg, noise_cfg, protocol_cfg = _load_config(Path(args.config))
    table = build_calibration_table(sensor_cfg, latency_cfg, noise_cfg, protocol_cfg)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)
    print(f"Wrote calibration table to {output.resolve()}")


if __name__ == "__main__":
    main()
