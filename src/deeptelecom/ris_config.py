"""Public passive aperture controls. No solver or runtime imports."""

from typing import Annotated, Literal

from pydantic import Field

from .base import Strict

Coord = Annotated[
    list[Annotated[float, Field(ge=-100000, le=100000)]], Field(min_length=3, max_length=3)
]
Name = Annotated[str, Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_-]{0,39}$")]
Passive = Annotated[float, Field(ge=0, le=1)]
Angle = Annotated[float, Field(ge=-1e6, le=1e6)]
AngleGrid = list[list[Angle]]


class ResponseTable(Strict):
    """Passive element responses [frequency, state], in Hz, rad and field amplitude."""

    voltage_v: list[float] | None = Field(
        default=None,
        min_length=2,
        max_length=256,
        description="Optional hardware voltage per state",
    )
    source: str = Field(min_length=1, max_length=200)
    frequencies_hz: list[Annotated[float, Field(gt=0)]] = Field(min_length=1, max_length=256)
    phase_rad: list[list[Angle]] = Field(min_length=1, max_length=256)
    amplitude: list[list[Passive]] = Field(min_length=1, max_length=256)


class RISPanel(Strict):
    device_id: Name = "panel"
    position_m: Coord
    normal: Coord
    roll_rad: float = 0
    column_axis: Coord | None = Field(
        default=None, description="Unit column direction perpendicular to normal, before roll"
    )
    row_spacing_m: float | None = Field(
        default=None, gt=0, le=0.15, description="Row pitch, defaults to spacing_m"
    )
    fill_factor: float = Field(
        default=1, gt=0, le=1, description="Active fraction of projected cell area"
    )

    @property
    def row_pitch_m(self):
        return self.spacing_m if self.row_spacing_m is None else self.row_spacing_m

    rows: int = Field(ge=1, le=128)
    columns: int = Field(ge=1, le=128)
    spacing_m: float = Field(gt=0, le=0.15)
    amplitude: Passive = 1
    cut_half_span_m: float = Field(
        default=1,
        ge=0,
        le=1e4,
        description="Half length of the 21-point cut through the reference RX port",
    )
    mode: Literal["off", "focus", "steer", "random", "fixed", "gradient", "codebook", "states"] = (
        "focus"
    )
    direction: Coord | None = Field(
        default=None,
        description="Outgoing world unit vector for steering to infinity. Incoming wave remains spherical.",
    )
    bits: int = Field(
        default=0, ge=0, le=8, description="0 continuous, otherwise phase quantization bits"
    )
    phase_rad: AngleGrid | None = None
    gradient_rad: list[Angle] | None = Field(default=None, min_length=2, max_length=2)
    codebook: list[AngleGrid] | None = Field(default=None, min_length=1, max_length=64)
    code_index: int | None = Field(default=None, ge=0)
    target_tx: Name | None = Field(None, description="Reference BS name, default first transmitter")
    target_rx: Name | None = Field(None, description="Reference UE name, default first receiver")
    target_tx_port: int = Field(default=0, ge=0, description="Zero-based reference TX port")
    target_rx_port: int = Field(default=0, ge=0, description="Zero-based reference RX port")
    focus_position_m: Coord | None = Field(
        None, description="Absolute focal point, default reference RX port"
    )
    phase_error_rad: AngleGrid | None = Field(
        None, description="Static phase offset per element [row,column]"
    )
    amplitude_scale: list[list[Passive]] | None = Field(
        None, description="Passive amplitude factor per element [row,column]"
    )
    response_table: ResponseTable | None = None
    state_index: list[list[Annotated[int, Field(ge=0, le=255)]]] | None = Field(
        None, description="Explicit table state IDs [row,column], states mode only"
    )
