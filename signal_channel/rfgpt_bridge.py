"""Thin RFGPT-to-DeepTelecom hand-off helpers.

The MATLAB generators remain the source of waveform semantics. This module
only normalizes their saved waveform and metadata into the signal/channel
package. It never infers technology or absolute RF calibration from pixels or
filenames.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Mapping

from .waveforms import Waveform, load_waveform


def load_rfgpt_waveform(
    path: str | Path,
    *,
    tx_id: str,
    technology: str | None = None,
    sample_rate_hz: float | None = None,
    center_frequency_hz: float | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> Waveform:
    """Load one RFGPT MATLAB/NPZ/CSV/IQ output with explicit provenance."""
    merged = dict(metadata or {})
    if technology is not None:
        merged["technology"] = technology
    merged["producer"] = "RFGPT/MATLAB_WaveGen_202608"
    return load_waveform(
        path,
        tx_id=tx_id,
        sample_rate_hz=sample_rate_hz,
        center_frequency_hz=center_frequency_hz,
        technology=technology,
        metadata=merged,
    )


def load_metadata_row_waveform(
    metadata_row: Mapping[str, Any],
    *,
    waveform_root: str | Path,
    tx_id: str,
    center_frequency_hz: float | None = None,
) -> Waveform:
    """Load a waveform referenced by an RFGPT ``metadata.csv`` row.

    Generator CSVs differ by technology. The adapter therefore uses only the
    common `file`/`rel_path` and `sample_rate`-like fields, while preserving the
    complete row in waveform metadata.
    """
    rel = metadata_row.get("rel_path") or metadata_row.get("file")
    if not rel:
        raise ValueError("metadata row must contain file or rel_path")
    source = Path(waveform_root) / str(rel)
    rate = None
    for key in ("sample_rate", "sample_rate_hz", "Fs", "fs"):
        if metadata_row.get(key) not in (None, ""):
            rate = float(metadata_row[key])
            break
    technology = str(metadata_row.get("technology") or "") or None
    return load_rfgpt_waveform(source, tx_id=tx_id, technology=technology,
                               sample_rate_hz=rate, center_frequency_hz=center_frequency_hz,
                               metadata={"rfgpt_metadata_row": dict(metadata_row)})


def read_metadata_csv(path: str | Path) -> list[dict[str, str]]:
    """Read an RFGPT generator CSV without assuming technology-specific columns."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))
