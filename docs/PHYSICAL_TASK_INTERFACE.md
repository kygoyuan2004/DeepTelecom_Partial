# Unified physical task interface

The repository now exposes `physical-task-v1` for a growing set of downstream
physical-layer tasks.  The interface binds every proposal to one verified
`deeptelecom-signal-channel-v0` manifest.

```text
agent proposal
  -> PhysicalTaskContract
  -> gateway capability and quality admission
  -> task adapter
  -> result artifact and hash
  -> schedule verification and rollback check
```

## Supported task types

| Task type | Agent role | Baseline adapter | Main metrics |
|---|---|---|---|
| `channel_estimation` | `channel_agent` | pilot-recovered taps to CFR | tap NMSE, CFR NMSE |
| `localization` | `localization_agent` | automatic TOA/TDOA when valid timing exists, otherwise power/geometry baseline | position error, timing or range residual |
| `beamforming` | `beamforming_agent` | wideband maximum-ratio transmission | beamforming gain, weight norm |
| `signal_recovery` | `signal_agent` | compare recovered IQ with the known RFGPT payload | EVM RMS, NMSE |
| `ber_estimation` | `signal_agent` | hard-decision QPSK sign-bit diagnostic | BER, bit errors |
| `cir_diagnostics` | `channel_agent` | path-resolved CIR plausibility checks | finite values, ordered delays, delay spread |
| `ofdm_diagnostics` | `signal_agent` | IQ FFT quality screen | PAPR, spectral flatness |
| `mimo_csi` | `channel_agent` | frequency-domain CSI matrix summary | singular values, effective rank, condition number |
| `localization_toa` | `localization_agent` | absolute-time multilateration | position error, clock bias, TOA residual |
| `localization_tdoa` | `localization_agent` | reference-anchor TDOA multilateration | position error, TDOA residual |

These adapters are deterministic research baselines.  The OFDM adapter is a
quality diagnostic and does not claim a numerology-aware demodulator.  The
current live manifest has one receiver antenna, so the MIMO CSI adapter records
that its rank is structurally limited.  The results remain
`physical_validation=unvalidated` until independent measurements or calibrated
scenes are supplied.

The `hybrid_geometry` localization method converts received power into a
free-space range prior, then fits a position to the transmitter coordinates
with a fixed receiver-height prior.  It records range residual and Jacobian
condition number so poor anchor geometry remains visible.  Two base stations
cannot uniquely determine an unconstrained three-dimensional position, so this
method emits `underdetermined_3d` or `ill_conditioned` warnings when appropriate.
It is an intermediate baseline and requires more anchors or time/angle
measurements for a production estimator.

## Run one persistent baseline

The input must be the `manifest.json` produced by the live MATLAB/Sionna signal
flow.  The command creates one immutable run directory.

```bash
python -m deeptelecom physical-task run \
  /path/to/signal/manifest.json \
  --out /path/to/runs/physical-task-baseline \
  --device cpu

python -m deeptelecom physical-task verify \
  /path/to/runs/physical-task-baseline
```

The extended signal and CIR tasks can be selected explicitly.  The default
baseline remains the original three tasks so existing experiments keep the
same contract count.

```bash
python -m deeptelecom physical-task run \
  /path/to/signal/manifest.json \
  --out /path/to/runs/physical-task-extended \
  --task-type signal_recovery \
  --task-type ber_estimation \
  --task-type cir_diagnostics
```

The output contains `plan.json`, `schedule.json`, `persistent_task.json`, one
directory per task, and an adapter artifact such as
`channel_estimation.npz`, `localization.npz`, or `beamforming.npz`.

## Start an 8-hour local persistent sweep

This controller runs one cycle per minute by default.  Each cycle changes one
controlled parameter and writes a new immutable result directory.  It records
successful and failed cycles in `events.jsonl` and updates `controller.json`.

```bash
python scripts/run_physical_task_persistent.py \
  /path/to/signal/manifest.json \
  --out /path/to/runs/physical-task-8h \
  --duration-hours 8 \
  --interval-s 60 \
  --device cpu
```

The controller is a local research process.  It does not dispatch hardware
commands, modify an existing result directory, or create an external scheduler.

After the controller finishes, create a compact report with

```bash
python scripts/summarize_physical_task_persistent.py \
  /path/to/runs/physical-task-8h
```

This writes `summary.json`, `summary.csv`, and `summary.md` alongside the
cycle directories.

## Contract example

```json
{
  "schema_id": "physical-task-v1",
  "task_id": "beamforming-point-001",
  "task_type": "beamforming",
  "agent_role": "beamforming_agent",
  "input_manifest": "/runs/signal/manifest.json",
  "input_sha256": "<manifest sha256>",
  "receiver_id": "point-001",
  "estimated_cost": 0.1,
  "exclusive": false,
  "device": "gpu",
  "parameters": {"power_budget": 1.0}
}
```

The gateway still owns station capabilities, quality thresholds, queue depth,
and rollback.  A physical worker receives only an admitted contract.

## TOA/TDOA timing observations

The live signal worker now emits `toa_s`, `tdoa_s`, and `toa_valid` from the
earliest valid Sionna path for every receiver/transmitter link. The TOA
adapter estimates a two-dimensional position plus receiver clock bias. The
TDOA adapter removes the clock bias using a reference base station. At least
three anchors are needed for a well-determined 2D TDOA estimate, and four
anchors are recommended when absolute TOA includes an unknown clock offset.

Run the geometry benchmark with four deterministic anchors using

```bash
PYTHONPATH=src python scripts/run_localization_toa_tdoa_benchmark.py \
  /path/to/signal/manifest.json \
  --out /path/to/runs/localization-toa-tdoa
```

The benchmark marks its timing observations as synthetic. It demonstrates the
estimator and multi-base-station geometry, but a physical accuracy claim must
use `toa_s` and `tdoa_s` generated by the live Sionna worker.

## Four-base-station live signal template

The repository now includes `signal_multibase`, a four-transmitter local-scene
template. Bind one independent MAT file to each transmitter and run

```bash
PYTHONPATH=src python scripts/run_multibase_signal_flow.py \
  --template src/deeptelecom/presets/signal_multibase.yaml \
  --scene-source /path/to/scene.xml \
  --out /path/to/runs/four-bs \
  --waveform bs-001=/path/to/LTE_UL_000001.mat \
  --waveform bs-002=/path/to/LTE_UL_000002.mat \
  --waveform bs-003=/path/to/LTE_UL_000003.mat \
  --waveform bs-004=/path/to/LTE_UL_000004.mat
```

This path is the physical follow-up to the synthetic benchmark. It uses the
same Sionna channel worker and writes live `toa_s`, `tdoa_s`, and `toa_valid`
arrays when the scene solver returns valid paths.

For a bounded persistent sweep with a new timing-noise seed every cycle, use

```bash
PYTHONPATH=src python scripts/run_localization_toa_tdoa_persistent.py \
  /path/to/signal/manifest.json \
  --out /path/to/runs/localization-toa-tdoa-persistent \
  --duration-hours 1 \
  --interval-s 60
```

Summarize a completed sweep with

```bash
PYTHONPATH=src python scripts/summarize_localization_toa_tdoa_persistent.py \
  /path/to/runs/localization-toa-tdoa-persistent
```
