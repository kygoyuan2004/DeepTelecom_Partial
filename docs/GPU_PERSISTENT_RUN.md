# GPU persistent experiment

The GPU runner is gated by a real NVIDIA preflight.  It refuses to label a
CPU or Apple Metal run as a CUDA experiment.  The preflight requires
`nvidia-smi` and the Mitsuba `cuda_ad_mono_polarized` variant.

```bash
PYTHONPATH=src python scripts/run_gpu_persistent.py \
  --manifest /data/persistent/signal/manifest.json \
  --scene-xml /data/persistent/compiled-scene/scene.xml \
  --out /data/persistent/runs/gpu-8h \
  --duration-hours 8 \
  --interval-s 60 \
  --samples-per-src 10000
```

Each successful cycle performs a CUDA Sionna `PathSolver` CIR smoke and runs
the eight physical task types currently exposed by the runner.  The physical task artifacts remain hash-bound to
the same live MATLAB/Sionna manifest.  Each result is marked
`physical_validation=unvalidated` until a calibrated reference is supplied.

On a host without an NVIDIA GPU, the runner writes `gpu_preflight.json`,
`controller.json`, and `events.jsonl` with `status=blocked_gpu_unavailable` and
exits with code 2.  This is intentional and prevents a false GPU claim.
