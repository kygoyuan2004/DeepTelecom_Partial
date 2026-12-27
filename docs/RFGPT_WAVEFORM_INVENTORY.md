# RFGPT waveform inventory

## Existing MATLAB waveform

The RFGPT workspace contains generated LTE uplink waveforms. The MATLAB
wrapper in this repository can regenerate the reproducible two-transmitter
pair when `DEEPTELECOM_RFGPT_ROOT` and `DEEPTELECOM_MATLAB` are configured.

```text
$RFGPT_ROOT/data/spectrum/training/Data/RFGPT_A100_generation/data/ood_v1_smoke/source_pool/lte/waveforms/test/LTE_UL_000001.mat
```

The file is a MATLAB v5 little-endian file. It was created on 2026-08-27 by
the RFGPT LTE spectrogram dataset generator. Its variables are

| variable | value |
| --- | --- |
| `y` | complex single, 38,400 samples |
| `Fs` | 3,840,000 Hz |
| `nfft` | 256 |
| `hop` | 256 |

The matching `test_metadata.csv` row identifies the sample as LTE UL, FDD,
UL_RMC A4-4, 3 MHz bandwidth, 15 resource blocks, and 10 subframes. The
recorded target and measured SNR are both about 21.359 dB.

## Independent two-transmitter pair

For a same-rate two-base-station experiment, use these two separate RFGPT
artifacts from the same source pool:

| transmitter | file | `y` shape | `Fs` | SHA-256 |
| --- | --- | --- | --- | --- |
| `bs-001` | `lte/waveforms/test/LTE_UL_000002.mat` | `(19200, 1)` | `1.92 MHz` | `ee29799e04f8c8d83b74cce455e6efb02fd70500a61695edca8e965a501240c` |
| `bs-002` | `lte/waveforms/test/LTE_UL_000003.mat` | `(19200, 1)` | `1.92 MHz` | `baaa57de4538991fb8bc65189cb284035004039baf58bce45cd8201a09321fb` |

The normalized complex correlation over the common 19,200-sample window is
`0.0907`, so `bs-002` can be passed as an independent waveform. Both files
contain `y`, `Fs`, `nfft`, and `hop` in MATLAB v5 format.

The file can be loaded by the signal-channel bridge with

```bash
PYTHONPATH=. python - <<'PY'
from signal_channel import load_rfgpt_waveform

waveform = load_rfgpt_waveform(
    "$RFGPT_ROOT/data/spectrum/training/Data/RFGPT_A100_generation/data/ood_v1_smoke/source_pool/lte/waveforms/test/LTE_UL_000001.mat",
    tx_id="bs-lte-001",
    technology="LTE-UL",
)
print(waveform.samples.shape, waveform.sample_rate_hz, waveform.duration_s)
PY
```

The repository wrapper can create a new one-sample LTE UL artifact with the
same `y`/`Fs` contract:

```bash
cd $DEEPTELECOM_REPO
$DEEPTELECOM_MATLAB -batch \
  "run('scripts/run_rfgpt_lte_waveform.m')"
```

The wrapper adds the RFGPT generator tree to the MATLAB path and calls
`lte_generator` with `save_waveform_only=true`, one training sample, one UL
RMC user, and a fixed seed. The current MATLAB account is valid through
2027-12-31, and the two-waveform wrapper has already generated the local
3.84 MHz pair used by the live Sionna experiment.

For temporary experiments, a copy is available at
`/private/tmp/rfgpt_preexisting/LTE_UL_000001.mat`.

## Other existing artifacts

The same source pool has 30 files each for LTE, NR uplink, NR downlink, NR
reference, UMTS, and Bluetooth. NR uplink files use `y_clean` with a 30.72 MHz
sample rate. NR downlink files use `y_clean` with a 122.88 MHz sample rate. NR
reference files use `y` with a 30.72 MHz sample rate. UMTS files use `y` with a
7.68 MHz sample rate. Bluetooth files use `y` with an 8 MHz sample rate.

## Generator configuration

Set `DEEPTELECOM_RFGPT_ROOT` to the RFGPT checkout and
`DEEPTELECOM_MATLAB` to the MATLAB executable before running the wrapper.
The generator uses one UL RMC user, 3 MHz bandwidth, fixed seed 42, and no
parallel pool so that the IQ samples are reproducible for a fixed MATLAB
release.
