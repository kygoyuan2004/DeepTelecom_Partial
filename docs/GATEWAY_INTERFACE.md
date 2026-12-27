# Live Sionna gateway interface

`agentic_gateway.sionna_gateway` exposes the reproducible bridge between the
DeepTelecom signal pipeline and the local Sionna RT environment. It resolves
the gateway virtual environment, the bridge scene, and the real
MATLAB-to-Sionna runner from the current checkout.

## Python API

```python
from pathlib import Path
from agentic_gateway import run_real_sionna_gateway

result = run_real_sionna_gateway(
    Path("scripts/artifacts/rfgpt_lte_matlab_two/train/LTE_UL_000001.mat"),
    Path("scripts/artifacts/rfgpt_lte_matlab_two/train/LTE_UL_000002.mat"),
    Path(".tmp/gateway_run"),
)
print(result["manifest_path"])
print(result["metrics"])
```

The function validates that the result contains a live Sionna RT execution
and two independent MAT waveform inputs before returning.

## Command line

From `DeepTelecom_Partial`, run

```bash
$DEEPTELECOM_GATEWAY_ROOT/.venv_gateway312/bin/python \
  -m agentic_gateway.sionna_gateway \
  --waveform-a scripts/artifacts/rfgpt_lte_matlab_two/train/LTE_UL_000001.mat \
  --waveform-b scripts/artifacts/rfgpt_lte_matlab_two/train/LTE_UL_000002.mat \
  --output $DEEPTELECOM_TMP/gateway_run
```

The command prints a JSON object containing the exact subprocess command,
manifest path, per-receiver recovery metrics, and short stdout/stderr tails.
The manifest contains pathloss, path-resolved CIR, 512-bin CFR, receiver
contributions, recovered payload arrays, the MAT file hash, and a stable
`sha256_samples` hash over the canonical IQ samples and sample rate.

The gateway is deterministic at the policy level. Numerical outputs still
depend on the scene XML, Sionna/Dr.Jit versions, and the MATLAB waveform
artifacts recorded in the manifest.

Weather can be enabled without changing the gateway contract by adding
`--weather-config generator/config/weather-rain25.json`. The command forwards
the configuration to the live runner, which applies ITU-R attenuation per path
before CIR-to-CFR conversion and records the weather block in the manifest.

## Feeding the multi-agent allocator

The manifest can be converted into an auditable `GatewayState`. When measured
SINR is absent, the bridge uses an explicitly marked EVM-derived quality proxy
for task ranking and preserves the manifest SHA-256 in the allocator result.

```python
from pathlib import Path
from agentic_gateway import gateway_state_from_manifest
from agentic_gateway.allocator import TaskRequest, allocate_tasks

state, provenance = gateway_state_from_manifest(
    Path("$DEEPTELECOM_TMP/deeptelecom_main_signal_flow_final_stable3/manifest.json")
)
decision = allocate_tasks(state, [TaskRequest(
    task_id="record-point-001", task_type="record_iq",
    receiver_id="point-001", required_capabilities=frozenset({"record_iq"}),
)])
```

`provenance["quality_source"]` distinguishes measured SINR from the proxy.
This keeps the allocator from presenting a derived quality score as a direct
physical measurement. The bridge rejects replay manifests by default unless
the caller explicitly opts out of the live-Sionna and independent-MAT checks.
