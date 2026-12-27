# Great Wall task v2

## Updated objective

The Great Wall task is now a reproducible physical-layer digital-twin experiment. A finite stone-wall segment is used as a local proxy for the Great Wall geometry so that the test does not depend on an unpinned external mesh. Two base stations transmit on a shared radio clock. The signal is propagated through a Sionna specular environment and a programmable RIS, with uniform ITU weather attenuation applied to the same link. Two ground receivers and one airborne receiver observe the link, while a UAV target contributes a synchronized echo. The run records the channel paths, CIR/CFR, RIS state, weather condition, multistatic echo and receiver grids.

The task has two coupled acceptance layers.

1. **Joint channel and sensing layer**
   - two base stations, three receivers and one moving UAV
   - live Sionna RT specular paths, with a finite ground and wall proxy
   - RIS control and coverage output
   - 25 mm/h rain plus gaseous attenuation
   - pilot-bearing multi-station communication grid
   - multistatic and RIS-coupled radar outputs

2. **Independent waveform recovery layer**
   - two independently generated RFGPT MATLAB LTE uplink waveforms
   - path-level CIR converted to CFR
   - multiple receiver points
   - pilot-based separation and recovery of each base-station waveform
   - NMSE and EVM reported per receiver and source

The two layers share the same experiment manifest and are evaluated separately. This avoids claiming that internally generated QPSK symbols in the joint solver are identical to the external MATLAB IQ waveform while still testing both physical-layer paths in one task report.

## Acceptance gates

| Gate | Required evidence |
|---|---|
| Geometry | `configs/great_wall_joint.yaml`, pinned request hash, finite ground and wall surfaces |
| Channel | live Sionna RT receipt, valid path count, CIR and CFR arrays |
| Weather | enabled ITU weather record with rain rate and gas settings |
| RIS | panel commands, phase state and coverage arrays |
| Multi-agent sensing | two BS, multi-static echo and synchronized UAV trajectory |
| Waveform recovery | two independent MAT hashes, per-point pilot residual, NMSE and EVM |
| Reproducibility | `joint.json` verification and a fresh rerun or replay |

The run remains `physical_validation=unvalidated` until measurements or an independently calibrated reference scene are supplied. Successful simulation is evidence that the pipeline is connected, not evidence of field accuracy.

## Re-run commands

```bash
export DRJIT_LIBLLVM_PATH=/path/to/libLLVM.dylib
export DYLD_LIBRARY_PATH=/path/to/zstd/lib:/path/to/llvm/lib

PYTHONPATH=src python -m deeptelecom joint validate configs/great_wall_joint.yaml
PYTHONPATH=src python -m deeptelecom joint generate configs/great_wall_joint.yaml --out outputs/great_wall_joint
PYTHONPATH=src python -m deeptelecom joint verify outputs/great_wall_joint
```

The independent MATLAB waveform layer is run with `scripts/run_deeptelecom_real_signal_flow.py --generate-matlab` after setting `DEEPTELECOM_RFGPT_ROOT` and `DEEPTELECOM_MATLAB`. Its output is the second stage of the task report.
