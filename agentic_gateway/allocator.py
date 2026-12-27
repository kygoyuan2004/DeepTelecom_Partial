"""Deterministic, explainable multi-agent gateway task allocation.

The allocator is deliberately a small policy layer. A learned agent may
propose task priorities or capabilities later, but the final assignment is
still checked against explicit physical state and produces a rollback record.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from typing import Any, Mapping


@dataclass(frozen=True)
class BaseStationState:
    base_station_id: str
    gateway_id: str
    capabilities: frozenset[str] = frozenset()
    cpu_load: float = 0.0
    queue_depth: int = 0
    battery_fraction: float = 1.0
    link_sinr_db: Mapping[str, float] = field(default_factory=dict)
    estimated_latency_ms: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= float(self.cpu_load) <= 1.0:
            raise ValueError("cpu_load must be in [0,1]")
        if int(self.queue_depth) < 0 or not 0.0 <= float(self.battery_fraction) <= 1.0:
            raise ValueError("queue_depth must be nonnegative and battery_fraction in [0,1]")


@dataclass(frozen=True)
class TaskRequest:
    task_id: str
    task_type: str
    receiver_id: str | None = None
    required_capabilities: frozenset[str] = frozenset()
    min_sinr_db: float = -10.0
    max_latency_ms: float = 1000.0
    priority: int = 0
    exclusive: bool = True
    estimated_cost: float = 0.1


@dataclass(frozen=True)
class GatewayState:
    gateway_id: str
    base_stations: tuple[BaseStationState, ...]
    run_id: str
    signal_channel_manifest_hash: str | None = None


def _stable_hash(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _score(base_station: BaseStationState, task: TaskRequest) -> tuple[float, list[str]] | None:
    missing = sorted(set(task.required_capabilities) - set(base_station.capabilities))
    if missing:
        return None
    sinr = float(base_station.link_sinr_db.get(task.receiver_id or "", -1000.0))
    latency = float(base_station.estimated_latency_ms.get(task.receiver_id or "", 1e9))
    if sinr < float(task.min_sinr_db) or latency > float(task.max_latency_ms):
        return None
    load_penalty = 0.55 * float(base_station.cpu_load) + 0.05 * int(base_station.queue_depth)
    energy_penalty = 0.3 * (1.0 - float(base_station.battery_fraction))
    quality_reward = 0.04 * (sinr - float(task.min_sinr_db))
    latency_reward = max(0.0, float(task.max_latency_ms) - latency) / max(float(task.max_latency_ms), 1.0)
    score = quality_reward + 0.5 * latency_reward - load_penalty - energy_penalty - float(task.estimated_cost)
    reasons = [f"SINR {sinr:.2f} dB", f"latency {latency:.2f} ms", f"load {base_station.cpu_load:.2f}"]
    return score, reasons


def allocate_tasks(state: GatewayState, tasks: list[TaskRequest]) -> dict[str, Any]:
    """Allocate tasks greedily by priority then auditable physical score.

    The returned object contains a ``rollback_point`` hash. It can be stored
    with each measurement batch so an online policy can revert when a new
    channel observation invalidates its assumptions.
    """
    available = list(state.base_stations)
    assignments: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    ordered = sorted(tasks, key=lambda item: (-int(item.priority), str(item.task_id)))
    for task in ordered:
        candidates: list[tuple[float, BaseStationState, list[str]]] = []
        for base_station in available:
            result = _score(base_station, task)
            if result is not None:
                candidates.append((result[0], base_station, result[1]))
        if not candidates:
            rejected.append({"task_id": task.task_id, "reason": "no_feasible_base_station"})
            continue
        score, selected, reasons = max(candidates, key=lambda item: (item[0], item[1].base_station_id))
        assignments.append({
            "task_id": task.task_id,
            "task_type": task.task_type,
            "base_station_id": selected.base_station_id,
            "gateway_id": selected.gateway_id,
            "receiver_id": task.receiver_id,
            "score": score,
            "reasons": reasons,
            "state": "planned",
        })
        if task.exclusive:
            available = [item for item in available if item.base_station_id != selected.base_station_id]
    snapshot = {
        "gateway_id": state.gateway_id,
        "run_id": state.run_id,
        "assignments": assignments,
        "rejected": rejected,
        "signal_channel_manifest_hash": state.signal_channel_manifest_hash,
    }
    return {**snapshot, "rollback_point": _stable_hash(snapshot)}
