# Adapted from DeepTelecom_Partial af1c173fb434a759eab0b4e1be703936e9784935 (Apache-2.0).
# Modified for root-constrained paths, explicit IQ variable selection and CSV validation.
"""Thin RFGPT-to-DeepTelecom hand-off helpers.

The MATLAB generators remain the source of waveform semantics. This module
only normalizes their saved waveform and metadata into the signal/channel
package. It never infers technology or absolute RF calibration from pixels or
filenames.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Mapping
from pathlib import Path, PureWindowsPath
from typing import Any

from ._io import file_bytes, scalar
from .waveforms import Waveform, load_waveform


def load_rfgpt_waveform(
    path: str | Path,
    *,
    tx_id: str,
    technology: str | None = None,
    sample_rate_hz: float | None = None,
    center_frequency_hz: float | None = None,
    metadata: Mapping[str, Any] | None = None,
    key: str | None = None,
    iq_keys: tuple[str, str] | None = None,
    layout: str = "auto",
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
        key=key,
        iq_keys=iq_keys,
        layout=layout,
    )


def load_metadata_row_waveform(
    metadata_row: Mapping[str, Any],
    *,
    waveform_root: str | Path,
    tx_id: str,
    center_frequency_hz: float | None = None,
    key: str | None = None,
    iq_keys: tuple[str, str] | None = None,
    layout: str = "auto",
) -> Waveform:
    """Load a waveform referenced by an RFGPT ``metadata.csv`` row.

    Generator CSVs differ by technology. The adapter therefore uses only the
    common `file`/`rel_path` and `sample_rate`-like fields, while preserving the
    complete row in waveform metadata.
    """
    rel = metadata_row.get("rel_path") or metadata_row.get("file")
    if not rel:
        raise ValueError("metadata row must contain file or rel_path")
    root = Path(waveform_root).resolve(strict=True)
    parts = PureWindowsPath(str(rel))
    if not root.is_dir() or parts.anchor or ".." in parts.parts or ":" in str(rel):
        raise ValueError("use a relative path within the waveform root")
    source = root.joinpath(*parts.parts).resolve()
    if not source.is_relative_to(root):
        raise ValueError("waveform outside root")
    rate_fields = {
        name: float(metadata_row[name])
        for name in ("sample_rate", "sample_rate_hz", "Fs", "fs")
        if metadata_row.get(name) not in (None, "")
    }
    rate = scalar(rate_fields, None, rate_fields.keys(), "sample_rate_hz", optional=True)
    technology = str(metadata_row.get("technology") or "") or None
    return load_rfgpt_waveform(
        source,
        tx_id=tx_id,
        technology=technology,
        sample_rate_hz=rate,
        center_frequency_hz=center_frequency_hz,
        metadata={"rfgpt_metadata_row": dict(metadata_row)},
        key=key,
        iq_keys=iq_keys,
        layout=layout,
    )


def read_metadata_csv(path: str | Path) -> list[dict[str, str]]:
    """Read an RFGPT generator CSV without assuming technology-specific columns."""
    raw = file_bytes(path, 4 * 1024**2)
    rows = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
    names = rows.fieldnames
    if not names or len(names) > 256 or len(set(names)) != len(names) or not all(names):
        raise ValueError("invalid metadata header")
    result = []
    for row in rows:
        if None in row or None in row.values() or len(result) >= 50000:
            raise ValueError("invalid or oversized metadata table")
        result.append(row)
    return result
