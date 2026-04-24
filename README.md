# DVS Detectability Simulation

This repository simulates a DVS characterization protocol where a bright patch turns on over a dark background, and detectability is measured as a function of integration time.

The simulation is designed to reproduce the hypothesis in three regimes:
- **Short windows:** near-zero patch response (latency-limited)
- **Intermediate windows:** rapidly rising patch response (latency distribution and mismatch)
- **Long windows:** growing background activity (BA) that degrades interpretation of simple ratios

## EMVA-like mapping

| EMVA1288 concept | Simulation analog |
|---|---|
| SNR vs exposure time | Patch detectability vs integration time |
| Dark noise | BA event rate in dark background |
| PRNU | Threshold mismatch and latency spread |
| Saturation | Patch activation plateau |
| Absolute sensitivity threshold | Minimum integration time where signal clearly exceeds BA |

## Model assumptions

- Patch response is captured with **first-event latency** per patch pixel.
- The patch stimulus is a **step ON/OFF function**:
  - ON transition at `t=0`
  - OFF transition at `protocol.step_off_time_us`
- Stimulus edges are non-ideal:
  - finite rise/fall times (`protocol.stimulus_rise_time_us`, `protocol.stimulus_fall_time_us`)
  - optical blur (`protocol.optical_blur_sigma_px`) applied to the patch contrast map
- Latency is sampled from a shifted log-normal distribution:
  - minimum latency floor (`min_latency_us`)
  - contrast and illuminance scaling
  - per-pixel mismatch (`threshold_mismatch_sigma`)
- OFF latency uses the same model, scaled by `latency.off_mean_scale`.
- ON/OFF thresholds are sampled per-pixel (`sensor.on_threshold_mean`, `sensor.off_threshold_mean`, `sensor.threshold_sigma_log`).
- Dead/high-threshold pixels are modeled by setting a fraction of patch pixels to never fire in-window.
- BA noise is modeled as independent Poisson activity with separate ON/OFF rates in both patch and background regions.
- OFF events can be suppressed if they occur inside `protocol.refractory_period_us` after ON (refractory clipping).
- Refractory period includes per-pixel spread (`sensor.refractory_sigma_log`).
- After OFF, the patch returns to listening (non-active) signal state.
- Pixel parameters (thresholds/refractory/noise scale/dead-hot flags) are persistent per run by default and can be resampled per repeat (`protocol.resample_each_repeat`).
- Optional `protocol.event_model: stateful` enables a multi-crossing threshold model in log-contrast space with optional adaptation (`protocol.adaptation_tau_us`).
- BA can include hot-pixel and illumination dependence terms (`noise.hot_pixel_fraction`, `noise.ba_illumination_exponent`, `noise.ba_rate_sigma_log`, `noise.ba_temporal_corr`).

## Event camera model details

### 1) Scene and stimulus

- The scene is a binary spatial mask: a centered square patch over background.
- Patch contrast amplitude is controlled by `latency.contrast` and transformed into a spatial contrast map.
- Finite optics are approximated by Gaussian blur (`protocol.optical_blur_sigma_px`) over the patch mask.
- Temporal stimulus is a single ON/OFF step:
  - ON edge at `t=0`
  - OFF edge at `t=protocol.step_off_time_us`
  - finite edge constants from `protocol.stimulus_rise_time_us` and `protocol.stimulus_fall_time_us`

### 2) Per-pixel parameter maps (persistent sensor state)

For patch pixels, the simulator samples persistent per-pixel properties once per run (or once per repeat if `protocol.resample_each_repeat=true`):

- `on_thresholds`, `off_thresholds`: lognormal around `sensor.on_threshold_mean`, `sensor.off_threshold_mean`
- threshold mismatch term from `sensor.threshold_mismatch_sigma`
- refractory scale from `sensor.refractory_sigma_log`
- `dead_mask` from `sensor.dead_pixel_fraction`
- `hot_mask` from `noise.hot_pixel_fraction`
- BA rate scaling map from `noise.ba_rate_sigma_log`

This creates fixed-pattern behavior that is closer to real sensors than drawing fully new pixel parameters every repeat.

### 3) Signal timing models

Two model modes are available:

- `protocol.event_model: first_event` (default)
  - Samples ON/OFF intrinsic latencies from shifted lognormal distributions.
  - Mean latency is scaled by contrast and illuminance:
    - effective mean proportional to `mean_latency_us / (contrast^contrast_exponent * illuminance^illuminance_exponent)`
  - ON/OFF threshold crossing delay from first-order edge response.
  - OFF candidate events can be suppressed by refractory clipping.

- `protocol.event_model: stateful`
  - Uses threshold crossings in a stateful log-contrast formulation.
  - Can emit multiple crossings per pixel in principle.
  - Optional adaptation compression via `protocol.adaptation_tau_us`.

### 4) Noise/background activity (BA)

- BA is modeled as Poisson-like activation with independent ON and OFF components.
- Patch/background ON/OFF BA rates start from `noise.ba_on_rate_hz` and `noise.ba_off_rate_hz`.
- BA can depend on illumination via `noise.ba_illumination_exponent`.
- BA can include temporal persistence via `noise.ba_temporal_corr`.
- Patch hot pixels (`hot_mask`) are forced to generate persistent BA contribution.

### 5) Event stream and activation frames

- `results/events.csv` contains polarity events with fields `t_us,x,y,polarity,source`.
- Activation sequence frames are cumulative state snapshots at each integration time:
  - patch state combines signal-active and BA-active logic
  - background state reflects BA ON/OFF state
  - color code: `0=silent`, `1=ON-like`, `2=OFF-like`
- Because frames are cumulative by integration time, long windows can show persistent ON-like activity from BA/hot pixels.

## Project layout

- `src/sim/model.py`: stochastic sensor and noise model
- `src/sim/metrics.py`: detectability metric computation
- `src/sim/protocol.py`: integration-time sweep orchestration
- `src/sim/run.py`: CLI entrypoint and plotting
- `config/default.yaml`: default simulation parameters
- `tests/test_metrics.py`: deterministic regression and behavior tests

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run simulation

```bash
PYTHONPATH=src python -m sim --config config/default.yaml --output-dir results
```

Optional overrides:

```bash
PYTHONPATH=src python -m sim --seed 42 --repeats 80
```

## Outputs

The run writes:
- `results/detailed_metrics.csv`: per-repeat/per-time metrics
- `results/summary_metrics.csv`: mean and std by integration time
- `results/patch_activation_vs_time.png`
- `results/background_activation_vs_time.png`
- `results/detectability_ratios_vs_time.png`
- `results/patch_background_ratio_vs_time.png`
- `results/step_refractory_vs_time.png`
- `results/blur_nonresponder_sweep.csv`: non-responder sweep versus blur sigma
- `results/blur_nonresponder_sweep.png`
- `results/events.csv`: polarity event stream (`t_us,x,y,polarity,source`)
- `results/event_polarity_counts_vs_time.png`
- `results/event_recent_window_counts_vs_time.png`
- `results/latency_means_vs_time.png`
- `results/on_off_asymmetry_vs_time.png`
- `results/activation_sequence/`: one simulated activation image per integration time
  - naming pattern: `frame_XXX_TYYYYYYus.png`
  - pixel states in frame title: `0=silent`, `1=ON-like`, `2=OFF-like` (shared for patch and background)

## Metrics: calculation and meaning

All primary metrics are computed in `src/sim/metrics.py` from boolean per-pixel activity arrays at each integration time `T`.

### Core fractions

- `patch_signal_fraction`
  - Calculation: `mean(patch_signal_active)`
  - Meaning: fraction of patch pixels currently in signal ON-active state (ON occurred, OFF not yet occurred).

- `patch_on_fraction`
  - Calculation: `mean(patch_on_active)`
  - Meaning: fraction of patch pixels that have produced ON by time `T`.

- `patch_off_fraction`
  - Calculation: `mean(patch_off_active)`
  - Meaning: fraction of patch pixels that have produced OFF by time `T`.

- `patch_refractory_blocked_fraction`
  - Calculation: `mean(patch_refractory_blocked)`
  - Meaning: fraction of patch pixels whose OFF was suppressed by refractory constraints.

- `patch_ba_fraction`
  - Calculation: `mean(patch_ba_active)`
  - Meaning: BA-only activation burden in the patch region.

- `patch_activated_fraction`
  - Calculation: `mean(patch_signal_active OR patch_ba_active)`
  - Meaning: total apparent patch activation (signal plus BA contamination).

- `patch_unresponsive_fraction`
  - Calculation: `max(1 - patch_activated_fraction, 0)`
  - Meaning: fraction of patch pixels with no activation by time `T`.

- `background_ba_on_fraction`
  - Calculation: `mean(background_ba_on_active)`
  - Meaning: ON-polarity BA occupancy in the background.

- `background_ba_off_fraction`
  - Calculation: `mean(background_ba_off_active)`
  - Meaning: OFF-polarity BA occupancy in the background.

- `background_false_activation_fraction`
  - Calculation: `mean(background_ba_active)`
  - Meaning: total false activation burden in background (aggregate BA).

### Ratio/derived detectability metrics

- `detectability_ratio`
  - Calculation: `patch_on_fraction / (1 - patch_on_fraction + eps)`
  - Meaning: cumulative ON detectability ratio (responded ON vs not-yet-responded ON).
  - This is the default monotonic detectability curve used in plots.

- `active_state_detectability_ratio`
  - Calculation: `patch_activated_fraction / (patch_unresponsive_fraction + eps)`
  - Meaning: legacy occupancy-based responsive/unresponsive ratio.
  - Caveat: can become non-monotonic around OFF transition by design.

- `patch_to_background_ratio` (preferred; legacy alias: `background_limited_ratio`)
  - Calculation: `patch_activated_fraction / (background_false_activation_fraction + eps)`
  - Meaning: SNR-like contrast between patch response and background BA burden.
  - Useful for identifying BA-limited long-window operation.

- `baseline_corrected_response`
  - Calculation: `max(patch_activated_fraction - patch_ba_fraction, 0)`
  - Meaning: crude BA-corrected patch response proxy.

### Physics-facing timing/asymmetry diagnostics

- `on_latency_mean_us`, `on_latency_std_us`
  - Calculation: mean/std of finite ON event times.
  - Meaning: central tendency and spread of ON timing.

- `off_latency_mean_us`, `off_latency_std_us`
  - Calculation: mean/std of finite OFF event times.
  - Meaning: central tendency and spread of OFF timing.

- `on_off_asymmetry_index`
  - Calculation: `(patch_on_fraction - patch_off_fraction) / (patch_on_fraction + patch_off_fraction + eps)`
  - Meaning: normalized ON-vs-OFF dominance indicator at each integration time.

## Interpretation guidance

- **Latency regime (very short windows):** patch metrics remain near zero, indicating latency floor.
- **Rising regime (intermediate windows):** detectability rises as more pixels fire.
- **BA-limited regime (long windows):** background activity rises and can dominate ratio-based interpretation.

For fair comparisons across conditions, tune and report:
- `contrast`, `illuminance`
- `ba_on_rate_hz`, `ba_off_rate_hz`
- BA realism controls (`hot_pixel_fraction`, `ba_illumination_exponent`, `ba_rate_sigma_log`, `ba_temporal_corr`)
- latency distribution (`mean_latency_us`, `sigma_log`)
- ON/OFF timing (`step_off_time_us`, `off_mean_scale`)
- stimulus dynamics and optics (`stimulus_rise_time_us`, `stimulus_fall_time_us`, `optical_blur_sigma_px`)
- threshold and refractory distributions (`on_threshold_mean`, `off_threshold_mean`, `threshold_sigma_log`, `refractory_sigma_log`)
- refractory (`refractory_period_us`)
- mismatch/dead-pixel terms (`threshold_mismatch_sigma`, `dead_pixel_fraction`)
- model-mode controls (`event_model`, `adaptation_tau_us`, `resample_each_repeat`)

## Run tests

```bash
PYTHONPATH=src pytest -q
```

## Calibration sweep

Generate reference-trend comparisons (latency vs illumination and contrast):

```bash
PYTHONPATH=src python -m sim.calibration --config config/default.yaml --output results/calibration_reference_comparison.csv
```
