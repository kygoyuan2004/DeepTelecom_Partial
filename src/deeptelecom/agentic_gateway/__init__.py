# SPDX-License-Identifier: Apache-2.0
# Adapted from kygoyuan2004/DeepTelecom_Partial at af1c173fb434a759eab0b4e1be703936e9784935.
# Modified for the deeptelecom namespace and auditable reservation APIs.
"""Auditable gateway task allocation for the signal/channel world model."""

from .allocator import (
    BaseStationState,
    GatewayState,
    TaskRequest,
    allocate_tasks,
    apply_allocation,
    rollback_allocation,
    verify_allocation,
)

__all__ = [
    "BaseStationState",
    "GatewayState",
    "TaskRequest",
    "allocate_tasks",
    "apply_allocation",
    "rollback_allocation",
    "verify_allocation",
]
__all__ += [
    "GatewayLayout",
    "build_command",
    "run_real_sionna_gateway",
    "gateway_state_from_manifest",
]


def __getattr__(name: str):
    if name in {"GatewayLayout", "build_command", "run_real_sionna_gateway"}:
        from .sionna_gateway import GatewayLayout, build_command, run_real_sionna_gateway

        return {
            "GatewayLayout": GatewayLayout,
            "build_command": build_command,
            "run_real_sionna_gateway": run_real_sionna_gateway,
        }[name]
    if name == "gateway_state_from_manifest":
        from .manifest_bridge import gateway_state_from_manifest

        return gateway_state_from_manifest
    raise AttributeError(name)
