"""Auditable gateway task allocation for the signal/channel world model."""

from .allocator import (
    BaseStationState,
    GatewayState,
    TaskRequest,
    allocate_tasks,
)
__all__ = ["BaseStationState", "GatewayState", "TaskRequest", "allocate_tasks"]
__all__ += ["GatewayLayout", "build_command", "run_real_sionna_gateway", "gateway_state_from_manifest"]


def __getattr__(name: str):
    if name in {"GatewayLayout", "build_command", "run_real_sionna_gateway"}:
        from .sionna_gateway import GatewayLayout, build_command, run_real_sionna_gateway
        return {"GatewayLayout": GatewayLayout, "build_command": build_command,
                "run_real_sionna_gateway": run_real_sionna_gateway}[name]
    if name == "gateway_state_from_manifest":
        from .manifest_bridge import gateway_state_from_manifest
        return gateway_state_from_manifest
    raise AttributeError(name)
