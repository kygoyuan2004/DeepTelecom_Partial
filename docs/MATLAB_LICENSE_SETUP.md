# MATLAB license setup for RFGPT generation

The local MATLAB installation is R2025b Update 7. The MathWorks account
`bohaowang@zju.edu.cn` has an Academic MATLAB license valid through
2027-12-31.

## Verify the current-user license

Run this from a normal terminal. MATLAB must be allowed to write its own
user cache under `~/Library/Application Support/MathWorks`.

```bash
HOME="$HOME" USER="$USER" LOGNAME="$LOGNAME" \
  $DEEPTELECOM_MATLAB -batch \
  "disp(version); disp(license('test','MATLAB'));"
```

The expected result is a R2025b version line followed by `1`.

## Generate two independent RFGPT waveforms

```bash
cd $DEEPTELECOM_REPO
HOME="$HOME" USER="$USER" LOGNAME="$LOGNAME" \
  $DEEPTELECOM_MATLAB -batch \
  "run('scripts/run_rfgpt_lte_two_waveforms.m')"
```

The files are written to
`scripts/artifacts/rfgpt_lte_matlab_two/train/`.
The reproducible entry point disables RFGPT's parallel pool so the seeded MAT
files remain stable across repeated runs on the same MATLAB release.

## Why the earlier error appeared

The earlier `MathWorks Licensing Error 10` with code `-10.3` came from a
process that could not use the current user's MATLAB cache. The valid
`license_e9c8252fe69903c3.mwlicx` package is present in the user's licensing
directory. No license file was edited or replaced.
