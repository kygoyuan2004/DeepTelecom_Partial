# DeepTelecom signal and channel integration v0

This slice adds a signal-level link beside the existing UAV micro-Doppler
generator. The legacy `signal_clean` field is a monostatic radar-return
approximation. It is not reused as a communication IQ stream.

## Unified contract

For receiver point `r`, base station `b`, path `l`, and sample `n`, the new
contract is

```text
y_r[n] = sum_b sum_l h[r,b,l,n] x_b[n - tau[r,b,l]] + w_r[n]
```

The minimum stored objects are `tx_iq[base_station, time]`,
`channel_taps[receiver, base_station, delay]`, `rx_iq[receiver, time]`, and a
link table with transmitter, receiver, delay, gain, Doppler, weather loss, and
source hashes. Spectrograms and semantic RF views are derived products. Raw
complex IQ and channel state remain the source of truth.

## What is implemented

`signal_channel/` is a CPU-only deterministic prototype. The output manifest
contract is [`schemas/signal-channel-v0.schema.json`](../schemas/signal-channel-v0.schema.json).
It provides

- adapters for RFGPT MATLAB `y`/`y_clean` plus `Fs`, NPZ/NPY, CSV IQ, and the
  explicit little-endian int16 IQIQ layout from
  `RFGPT_CSV_IQ_Interface_20261017`;
- integer-delay multipath channels with complex gain, Doppler, and weather
  loss, plus a time-varying flat-fading adapter for a Sionna-exported CSI trace;
- many transmitters and receiver points with per-link contributions preserved;
- orthogonal pilot preambles, ridge least-squares multipath estimation, source
  separation, and regularized frequency-domain equalization;
- a small demo and tests that report channel-estimation error, IQ NMSE, EVM,
  and per-source recovery.

Run the synthetic smoke demo from this repository root:

```bash
PYTHONPATH=deeptelecom_journal/DeepTelecom_Partial \
  python examples/signal_channel_demo/run_demo.py
```

Run the tests:

```bash
PYTHONPATH=deeptelecom_journal/DeepTelecom_Partial \
  python -m unittest discover -s tests -p 'test_signal_channel.py'
```

## RFGPT hand-off

The MATLAB generators remain unchanged. For each base station, export one
waveform (`y_clean` or `y`) and its `Fs`, then load it with
`signal_channel.load_waveform`. Assign the resulting `Waveform.tx_id` to a
base station. This first slice treats one RFGPT composite waveform as one
logical transmitter. Splitting MATLAB's internal users into separate emitters
is a later adapter task because the existing generators generally save only
the post-mix composite.

The RFGPT IQ VLM path is a separate downstream view. It should consume the
received raw IQ and a derived magnitude spectrogram. A complex STFT image is
not a replacement for raw IQ. Protocol labels, center frequency, and dBm are
never guessed from an unlabeled capture.

Run the path-level replay with the existing RFGPT LTE UL artifact:

```bash
PYTHONPATH=deeptelecom_journal/DeepTelecom_Partial \
  python examples/signal_channel_demo/run_sionna_artifact_e2e.py \
  --mat $RFGPT_ROOT/data/spectrum/training/Data/\
RFGPT_A100_generation/data/ood_v1_smoke/source_pool/lte/waveforms/test/\
LTE_UL_000001.mat \
  --output /tmp/deeptelecom_sionna_artifact_e2e
```

The replay serializes one artifact per base-station/receiver link, reloads it
through `load_sionna_artifact`, evaluates `H(f)` from path gains and delays,
keeps a path-summed CSI compatibility branch, and runs the multi-point source
separator. The current replay uses deterministic path fixtures so it can run
without a Sionna GPU. `live_sionna_rt` is false until the artifact comes from
`solve_sionna_link` in a Sionna RT environment.

MATLAB v5 loading requires a Python environment with `scipy.io`. The verified
run used `$DEEPTELECOM_GATEWAY_ROOT/.venv_gateway312/bin/python`.

## Sionna hand-off

The external [`SionnaEM`](https://github.com/kygoyuan2004/SionnaEM) repository
is an important reference for this bridge. Its documented Step 8--9 pipeline
already covers Blender-to-Sionna scene loading, multi-base-station pathloss,
CSI extraction, and CIR-to-CFR utilities. Its Micro-Doppler modulator also
shows how a static RT result can receive a time-varying post-processing layer.
Those capabilities are complementary to this signal slice. SionnaEM does not
by itself provide the RFGPT waveform adapter, per-transmitter communication
IQ bookkeeping, or pilot-based source recovery implemented here.

The current public DeepTelecom generator saves `csi_one_way`, which is a sum
of path coefficients after the path axis has been reduced. It is useful as a
time-varying flat-fading trace and is accepted by
`load_time_varying_csi`. It is not a path-resolved CIR/CFR. A future Sionna
backend must export per-path coefficients, delays, angles, and material/
weather identifiers before claiming full waveform convolution.

## Physical scope and limits

This is a validated integration slice, not the complete DeepTelecom v4/v5
world model. The reference channel preserves continuous delays with a linear
two-tap fractional-delay kernel and uses known orthogonal pilots. Real
simultaneous emitters require a synchronization contract,
fractional-delay filtering, carrier offsets, clock offsets, antenna/MIMO
state, and channel estimation under those impairments. Those are explicit
next milestones. The result already proves the required software seam:
RFGPT waveform -> channel state -> multi-point received IQ -> decoupled
waveform recovery.
