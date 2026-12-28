# Unified physical task interface

The repository now exposes `physical-task-v1` for three downstream physical
layer tasks.  The interface binds every proposal to one verified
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
| `localization` | `localization_agent` | received-power centroid or hybrid range geometry | position error, range residual, geometry condition |
| `beamforming` | `beamforming_agent` | wideband maximum-ratio transmission | beamforming gain, weight norm |

These adapters are deterministic research baselines.  The results remain
`physical_validation=unvalidated` until independent measurements or calibrated
scenes are supplied.

The `hybrid_geometry` localization method converts received power into a
free-space range prior, then fits a position to the transmitter coordinates
with a fixed receiver-height prior.  It records range residual and Jacobian
condition number so poor anchor geometry remains visible.  Two base stations
cannot uniquely determine an unconstrained three-dimensional position, so this
method is an intermediate baseline and requires more anchors or time/angle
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
