# White Paper: Event-Camera Detectability Characterization

## Abstract

This project implements a simulation framework for event-camera characterization under a canonical step stimulus: a bright central patch turns ON at `t=0` and OFF at a configurable later time over a dark background. The primary goal is to quantify detectability as a function of integration time while explicitly separating latency-limited response, signal emergence, and background-activity-limited behavior. The framework maps familiar image-sensor ideas (e.g., SNR vs exposure, dark noise, PRNU, saturation) into event-camera analogs and produces a complete artifact set: per-repeat metrics, aggregated summaries, event streams, parameter sweeps, and diagnostic plots.

## 1. Motivation and Problem Statement

Conventional event-camera benchmarking often focuses on qualitative behavior or single operating points. This repository targets a more systematic protocol: sweep integration time and measure the trade-off between signal visibility and background activity (BA). The motivation is to recover three practical operating regimes:

- **Latency-limited regime** (short windows): signal has not yet arrived.
- **Transition regime** (intermediate windows): large growth in responders.
- **BA-limited regime** (long windows): accumulated noise and hot-pixel activity degrade interpretability.

The simulation is intentionally EMVA-inspired:

- SNR vs exposure -> detectability vs integration time.
- Dark noise -> BA event rate.
- PRNU/fixed pattern -> threshold mismatch and latency spread.
- Saturation -> responder plateau.

## 2. Event Camera Model

## 2.1 Scene and Stimulus

The scene is a binary spatial pattern: centered square patch and complementary background. A finite-optics approximation applies Gaussian blur to the patch mask, generating a per-pixel contrast map in the patch region. Temporal stimulation is a single ON/OFF step with non-ideal edge constants.

Key controls:

- Geometry: `sensor.width`, `sensor.height`, `sensor.patch_size`
- Contrast/illumination: `latency.contrast`, `latency.illuminance`
- Edge dynamics: `protocol.stimulus_rise_time_us`, `protocol.stimulus_fall_time_us`
- OFF timing: `protocol.step_off_time_us`
- Blur: `protocol.optical_blur_sigma_px`

## 2.2 Pixel Parameterization (Persistent Fixed Pattern)

Patch pixels are assigned a persistent parameter map (optionally resampled per repeat):

- ON/OFF thresholds (lognormal around mean values)
- Threshold mismatch factor
- Refractory scale factor
- Dead-pixel mask
- Hot-pixel mask
- BA per-pixel rate scale

This creates repeat-consistent fixed-pattern effects unless `protocol.resample_each_repeat=true`.

## 2.3 Signal Event Timing

The default `first_event` model samples ON and OFF intrinsic latency from shifted lognormal distributions:

- Effective mean latency:
  \[
  \mu_{\mathrm{eff}} \propto \frac{\mu}{\mathrm{contrast}^{\alpha}\,\mathrm{illuminance}^{\beta}}
  \]
- Threshold-crossing delays for finite edges:
  \[
  t_{\mathrm{cross}} = -\tau \ln\left(1 - \frac{\theta}{C}\right),\quad C>\theta
  \]

OFF events are generated after the OFF step and may be suppressed by refractory clipping:

- OFF suppressed if:
  \[
  t_{\mathrm{off,cand}} - t_{\mathrm{on}} < t_{\mathrm{refractory}}
  \]

An alternative `stateful` model simulates multiple threshold crossings in log-contrast space, with optional adaptation thinning via `protocol.adaptation_tau_us`.

## 2.4 Background Activity and Noise

BA uses a Poisson activation model with independent ON/OFF rates:

\[
P(\mathrm{activation\ in\ window}) = 1 - e^{-\lambda T}
\]

The model supports:

- Separate ON/OFF BA rates (`noise.ba_on_rate_hz`, `noise.ba_off_rate_hz`)
- Illumination scaling (`noise.ba_illumination_exponent`)
- Per-pixel BA dispersion (`noise.ba_rate_sigma_log`)
- Temporal persistence (`noise.ba_temporal_corr`)
- Hot-pixel forcing (`noise.hot_pixel_fraction`)

## 2.5 Event and Frame Outputs

- Event stream schema: `t_us, x, y, polarity, source`
- Source labels distinguish signal and BA channels.
- Activation sequence uses per-pixel state coding:
  - `0`: silent/listening
  - `1`: ON-like active
  - `2`: OFF-like transition

## 3. Metric Definitions and Calculation

Metrics are computed from boolean activity arrays at each integration time `T`.

### 3.1 Core fractions

- `patch_signal_fraction = mean(patch_signal_active)`
- `patch_on_fraction = mean(patch_on_active)`
- `patch_off_fraction = mean(patch_off_active)`
- `patch_refractory_blocked_fraction = mean(patch_refractory_blocked)`
- `patch_ba_fraction = mean(patch_ba_active)`
- `patch_activated_fraction = mean(patch_signal_active OR patch_ba_active)`
- `patch_unresponsive_fraction = max(1 - patch_activated_fraction, 0)`
- `background_ba_on_fraction = mean(background_ba_on_active)`
- `background_ba_off_fraction = mean(background_ba_off_active)`
- `background_false_activation_fraction = mean(background_ba_active)`

### 3.2 Detectability and ratio metrics

- **Monotonic detectability proxy (default):**
  \[
  \mathrm{detectability\_ratio}=
  \frac{\mathrm{patch\_on\_fraction}}{1-\mathrm{patch\_on\_fraction}+\epsilon}
  \]
- **Legacy active-state detectability:**
  \[
  \mathrm{active\_state\_detectability\_ratio}=
  \frac{\mathrm{patch\_activated\_fraction}}{\mathrm{patch\_unresponsive\_fraction}+\epsilon}
  \]
- **Patch-to-background ratio:**
  \[
  \mathrm{patch\_to\_background\_ratio}=
  \frac{\mathrm{patch\_activated\_fraction}}{\mathrm{background\_false\_activation\_fraction}+\epsilon}
  \]
- `background_limited_ratio` is a backward-compatible alias.
- **BA-corrected response:** `max(patch_activated_fraction - patch_ba_fraction, 0)`

### 3.3 Timing and polarity diagnostics

- `on_latency_mean_us`, `on_latency_std_us`
- `off_latency_mean_us`, `off_latency_std_us`
- ON/OFF asymmetry index:
  \[
  \frac{\mathrm{patch\_on\_fraction}-\mathrm{patch\_off\_fraction}}
  {\mathrm{patch\_on\_fraction}+\mathrm{patch\_off\_fraction}+\epsilon}
  \]

## 4. Pipeline and Reproducibility

End-to-end execution:

1. Load YAML config (`config/default.yaml`).
2. Instantiate sensor/latency/noise/protocol dataclasses.
3. Build masks and blurred contrast map.
4. Sample persistent patch pixel parameter map.
5. For each repeat and integration time:
   - Generate patch ON/OFF states.
   - Generate patch/background BA states.
   - Compute metrics.
6. Aggregate means and standard deviations by integration time.
7. Save CSVs, plots, activation frames, event stream, and blur sweep.

Primary run command:

```bash
PYTHONPATH=src python -m sim --config config/default.yaml --output-dir results
```

## 5. Output Artifacts and Interpretation

## 5.1 Tabular outputs

- `results/detailed_metrics.csv`: per-repeat, per-time full metric set.
- `results/summary_metrics.csv`: grouped means and standard deviations by integration time.
- `results/events.csv`: polarity event list with source attribution.
- `results/blur_nonresponder_sweep.csv`: blur sigma versus threshold-limited non-responder fraction.

## 5.2 Plot outputs

- `patch_activation_vs_time.png`
- `background_activation_vs_time.png`
- `detectability_ratios_vs_time.png`
- `patch_background_ratio_vs_time.png`
- `step_refractory_vs_time.png`
- `latency_means_vs_time.png`
- `on_off_asymmetry_vs_time.png`
- `event_polarity_counts_vs_time.png`
- `event_recent_window_counts_vs_time.png`
- `blur_nonresponder_sweep.png`
- `activation_sequence/frame_XXX_TYYYYYYus.png`

## 5.3 Observations from current results

From `results/summary_metrics.csv`:

- Very short windows (`2-20 us`) show near-zero `patch_on_fraction`, matching latency-limited behavior.
- ON response rises sharply by `60-320 us` (e.g., `patch_on_fraction` ~0.044 at `60 us`, ~0.795 at `180 us`, ~0.959 at `320 us`).
- After the OFF step (`500 us`), `patch_off_fraction` rises (e.g., ~0.973 by `1000 us`), and `patch_signal_fraction` drops as expected.
- BA burden increases with window length (`background_false_activation_fraction` rises to ~0.145 at `56000 us`), reducing patch/background ratio toward unity.
- ON latency mean is stable near ~134 us; OFF latency mean near ~635 us, consistent with configured timing and OFF offset.

## 6. Parameterization and Sensitivity Knobs

High-impact controls for studies and sweeps:

- **Sensor/fixed pattern:** threshold means and spreads, mismatch sigma, dead pixels, refractory spread.
- **Latency physics:** min/mean/sigma, contrast and illumination exponents, OFF scale factor.
- **BA realism:** ON/OFF rates, hot pixels, illumination exponent, per-pixel BA spread, temporal correlation.
- **Protocol:** integration-time grid, repeats, seed, OFF-step time, rise/fall constants, blur, refractory period, event model mode.

## 7. Validation and Test Coverage

The test suite exercises major behavioral contracts, including:

- deterministic seeding and reproducibility,
- monotonic trends in low-noise settings,
- ratio finiteness/saturation behavior,
- refractory blocking behavior,
- blur sweep behavior,
- event stream schema and polarity sanity,
- `resample_each_repeat` effects,
- stateful-mode sanity checks.

## 8. Limitations and Caveats

- `patch_to_background_ratio` can become numerically huge when background activation is near zero at short windows; this is expected from a small denominator.
- `active_state_detectability_ratio` is intentionally non-monotonic near the OFF transition and should not be used as the sole detectability objective.
- In the current protocol path, stateful mode is reduced to first ON/OFF timing for many summary fractions, so full multi-event richness is not fully reflected in those metrics.
- Event stream generation is one realization up to max integration time, not a per-repeat stream archive.

## 9. Recommended Reporting Template for Experiments

For publication-grade comparisons, report:

1. Full config (`sensor`, `latency`, `noise`, `protocol`) and random seed.
2. Detectability curves (`detectability_ratio`, `patch_to_background_ratio`) with uncertainty bands.
3. Transition landmarks (e.g., integration time at 10%, 50%, 90% ON responders).
4. BA-limited boundary where patch/background ratio approaches a threshold (e.g., 2x or 1x).
5. Latency and asymmetry diagnostics to explain curve shape.

## 10. Conclusion

This codebase provides a practical and extensible framework for event-camera detectability characterization across integration time. Its key contribution is not only generating detectability curves, but decomposing those curves into physically interpretable components: latency, threshold spread, refractory effects, and BA accumulation. The resulting outputs support rigorous protocol design, fair condition-to-condition comparison, and principled selection of integration windows for event-based sensing applications.
