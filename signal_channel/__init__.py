"""Signal-level DeepTelecom prototype.

The package is intentionally independent from the legacy UAV echo output. It
uses a canonical complex-baseband waveform, an explicit multi-path channel,
and a pilot-based multi-transmitter receiver.
"""

from .waveforms import Waveform, load_waveform, qpsk_waveform, write_waveform_npz
from .channels import (
    ChannelPath,
    LinkChannel,
    TimeVaryingFlatChannel,
    MultiBaseStationScene,
    free_space_path,
    load_time_varying_csi,
)
from .separation import (
    orthogonal_pilots,
    build_training_frames,
    separate_and_recover,
)
from .rfgpt_bridge import load_rfgpt_waveform, load_metadata_row_waveform, read_metadata_csv
from .sionna_adapter import (
    cir_to_cfr,
    cir_samples_to_cfr,
    pathloss_db_to_gain,
    TimeVaryingMultipathChannel,
    SionnaChannelArtifact,
    artifact_from_cir,
    artifact_from_csi,
    load_sionna_artifact,
    solve_sionna_link,
    save_sionna_artifact,
)

__all__ = [
    "Waveform",
    "load_waveform",
    "qpsk_waveform",
    "write_waveform_npz",
    "ChannelPath",
    "LinkChannel",
    "TimeVaryingFlatChannel",
    "MultiBaseStationScene",
    "free_space_path",
    "load_time_varying_csi",
    "orthogonal_pilots",
    "build_training_frames",
    "separate_and_recover",
    "load_rfgpt_waveform",
    "load_metadata_row_waveform",
    "read_metadata_csv",
    "cir_to_cfr",
    "cir_samples_to_cfr",
    "pathloss_db_to_gain",
    "TimeVaryingMultipathChannel",
    "SionnaChannelArtifact",
    "artifact_from_cir",
    "artifact_from_csi",
    "load_sionna_artifact",
    "solve_sionna_link",
    "save_sionna_artifact",
]
