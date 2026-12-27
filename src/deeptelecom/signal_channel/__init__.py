# Adapted from DeepTelecom_Partial af1c173fb434a759eab0b4e1be703936e9784935 (Apache-2.0).
# Public exports retained under deeptelecom.signal_channel.
"""Signal-level DeepTelecom API.

The package is intentionally independent from the legacy UAV echo output. It
uses a canonical complex-baseband waveform, an explicit multi-path channel,
and a pilot-based multi-transmitter receiver.
"""

from .channels import (
    ChannelPath,
    LinkChannel,
    MultiBaseStationScene,
    TimeVaryingFlatChannel,
    free_space_path,
    load_time_varying_csi,
)
from .rfgpt_bridge import load_metadata_row_waveform, load_rfgpt_waveform, read_metadata_csv
from .separation import (
    build_training_frames,
    orthogonal_pilots,
    separate_and_recover,
)
from .sionna_adapter import (
    SionnaChannelArtifact,
    TimeVaryingMultipathChannel,
    artifact_from_cir,
    artifact_from_csi,
    cir_samples_to_cfr,
    cir_to_cfr,
    load_sionna_artifact,
    pathloss_db_to_gain,
    save_sionna_artifact,
    solve_sionna_link,
)
from .waveforms import Waveform, load_waveform, qpsk_waveform, write_waveform_npz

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
