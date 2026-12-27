# Weather-enabled Sionna and RFGPT integration

The GitHub weather merge is now present on the local `main` branch at
`d7561a2cc4eb5bfb8e0de136851e8eb9291eeae1`. It adds an opt-in ITU-R model for
gas, rain, and fog attenuation in the UAV generator.

The live MATLAB-to-Sionna runner now accepts the same configuration through
`--weather-config`. The runner extracts the path-resolved CIR, applies the
weather loss to each valid path coefficient, then computes CFR and propagates
the two independent RFGPT waveforms through the resulting multi-point channel.
The manifest records the weather metadata and sets
`propagation.weather_attenuation=true`.

## Reproduce the weather-enabled main flow

```bash
cd $DEEPTELECOM_REPO
PYTHONPATH=generator/src \
  $DEEPTELECOM_GATEWAY_ROOT/.venv_gateway312/bin/python \
  scripts/run_deeptelecom_real_signal_flow.py \
  --waveform-a scripts/artifacts/rfgpt_lte_matlab_two/train/LTE_UL_000001.mat \
  --waveform-b scripts/artifacts/rfgpt_lte_matlab_two/train/LTE_UL_000002.mat \
  --weather-config generator/config/weather-rain25.json \
  --scene-profile bridge --max-depth 2 --pilot-length 256 \
  --output $DEEPTELECOM_TMP/deeptelecom_weather_signal_flow
```

The default runner remains clear-air when `--weather-config` is omitted.

## Verified smoke output

The 256-sample smoke run was written to
`$DEEPTELECOM_TMP/main_weather_smoke/manifest.json`.
It verified

- live Sionna RT execution
- two independent MATLAB waveforms
- ITU-R weather metadata in the manifest
- per-path attenuation before CIR-to-CFR conversion
- multi-point recovery and allocator preview generation

The offline weather validation reports `formula_status=PASS`. Its three known
P.838-3 Table 5 printed-value residuals remain recorded as
`table5_status=FAIL` with `table5_regression_ok=true`, matching the merged PR's
documented validation policy.

The current experiment report still describes the clear-air stable baseline.
Weather-enabled results should be compared against that baseline as a separate
manifest version because attenuation changes path gains and recovery metrics.
