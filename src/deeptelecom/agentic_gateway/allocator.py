# SPDX-License-Identifier: Apache-2.0
# Adapted from kygoyuan2004/DeepTelecom_Partial at af1c173fb434a759eab0b4e1be703936e9784935.
# Modified to validate physical state, track reservations, and verify or undo plans.
"""Deterministic gateway planning. This module never dispatches a physical action."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass, replace
from fractions import Fraction
from types import MappingProxyType
from typing import Any


def _name(value, key):
    if not isinstance(value, str) or not value or value.strip() != value or not value.isprintable():
        raise ValueError(f"{key} must be a nonempty printable identifier")
    return value


def _number(value, key, lower=-math.inf, upper=math.inf):
    if type(value) not in (int, float):
        raise ValueError(f"{key} must be numeric")
    try:
        n = float(value)
    except OverflowError as e:
        raise ValueError(f"{key} out of range") from e
    if not math.isfinite(n) or not lower <= n <= upper:
        raise ValueError(f"invalid {key}")
    return n


def _integer(value, key, minimum=0):
    if type(value) is not int or not minimum <= value <= 2**53 - 1:
        raise ValueError(f"invalid integral {key}")
    return value


def _boolean(value, key):
    if type(value) is not bool:
        raise ValueError(f"{key} must be a boolean")
    return value


def _identifiers(values, key):
    if not isinstance(values, (set, frozenset, tuple, list)):
        raise ValueError(f"{key} must contain identifiers")
    result = frozenset(_name(v, key) for v in values)
    if len(result) != len(values):
        raise ValueError(f"duplicate {key}")
    return result


def _digest(value, key):
    if not isinstance(value, str) or not re.fullmatch("[a-f0-9]{64}", value):
        raise ValueError(f"invalid {key} SHA256")
    return value


def _mapping(values, key):
    if not isinstance(values, Mapping):
        raise ValueError(f"invalid {key} mapping")
    return {_name(k, key): v for k, v in values.items()}


def _plain(value):
    """Convert typed, immutable snapshots to stable JSON without default=str."""
    if is_dataclass(value):
        return {f.name: _plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, frozenset):
        return sorted(value)
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _canonical(value):
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf8")


def _stable_hash(payload):
    return hashlib.sha256(_canonical(_plain(payload))).hexdigest()


@dataclass(frozen=True)
class BaseStationState:
    """CPU and battery are fractions. Queue depths count jobs. Latency is in ms.

    The historical link_sinr_db field can contain an EVM score. Always inspect
    quality_source with it, or use the quality_db alias.
    """

    base_station_id: str
    gateway_id: str
    capabilities: frozenset[str] = frozenset()
    cpu_load: float = 0.0
    queue_depth: int = 0
    battery_fraction: float = 1.0
    link_sinr_db: Mapping[str, float] = field(default_factory=dict)
    estimated_latency_ms: Mapping[str, float] = field(default_factory=dict)
    quality_source: Mapping[str, str] = field(default_factory=dict)
    max_queue_depth: int | None = None
    available: bool = True

    def __post_init__(self):
        _name(self.base_station_id, "base_station_id")
        _name(self.gateway_id, "gateway_id")
        _boolean(self.available, "available")
        _integer(self.queue_depth, "queue_depth")
        if self.max_queue_depth is not None:
            _integer(self.max_queue_depth, "max_queue_depth")
            if self.queue_depth > self.max_queue_depth:
                raise ValueError("queue_depth exceeds max_queue_depth")
        for key in ("cpu_load", "battery_fraction"):
            object.__setattr__(self, key, _number(getattr(self, key), key, 0, 1))
        object.__setattr__(self, "capabilities", _identifiers(self.capabilities, "capabilities"))
        quality = _mapping(self.link_sinr_db, "link_sinr_db")
        latency = _mapping(self.estimated_latency_ms, "estimated_latency_ms")
        sources = _mapping(self.quality_source, "quality_source")
        if not sources:
            sources = {key: "reported_sinr_db" for key in quality}
        if sources.keys() != quality.keys() or any(
            v not in ("reported_sinr_db", "evm_rms_proxy_db") for v in sources.values()
        ):
            raise ValueError("quality_source must identify each available link")
        object.__setattr__(self, "quality_source", MappingProxyType(sources))
        object.__setattr__(
            self,
            "link_sinr_db",
            MappingProxyType({k: _number(v, "link_sinr_db") for k, v in quality.items()}),
        )
        object.__setattr__(
            self,
            "estimated_latency_ms",
            MappingProxyType(
                {k: _number(v, "estimated_latency_ms", 0) for k, v in latency.items()}
            ),
        )

    @property
    def quality_db(self):
        return self.link_sinr_db


@dataclass(frozen=True)
class TaskRequest:
    """One proposed job. estimated_cost reserves a fraction of one station's CPU."""

    task_id: str
    task_type: str
    receiver_id: str | None = None
    required_capabilities: frozenset[str] = frozenset()
    min_sinr_db: float = -10.0
    max_latency_ms: float = 1000.0
    priority: int = 0
    exclusive: bool = True
    estimated_cost: float = 0.1
    allow_evm_proxy: bool = True

    def __post_init__(self):
        _name(self.task_id, "task_id")
        _name(self.task_type, "task_type")
        if self.receiver_id is not None:
            _name(self.receiver_id, "receiver_id")
        _integer(self.priority, "priority", -(2**53 - 1))
        _boolean(self.exclusive, "exclusive")
        _boolean(self.allow_evm_proxy, "allow_evm_proxy")
        object.__setattr__(
            self,
            "required_capabilities",
            _identifiers(self.required_capabilities, "required_capabilities"),
        )
        object.__setattr__(self, "min_sinr_db", _number(self.min_sinr_db, "min_sinr_db"))
        object.__setattr__(
            self, "max_latency_ms", _number(self.max_latency_ms, "max_latency_ms", 0)
        )
        cost = _number(self.estimated_cost, "estimated_cost", 0, 1)
        if not cost:
            raise ValueError("estimated_cost must be positive")
        object.__setattr__(self, "estimated_cost", cost)


@dataclass(frozen=True)
class GatewayState:
    gateway_id: str
    base_stations: tuple[BaseStationState, ...]
    run_id: str
    signal_channel_manifest_hash: str | None = None
    planned_tasks: Mapping[str, str] = field(default_factory=dict)
    exclusive_stations: frozenset[str] = frozenset()
    manifest_pinned: bool = False

    def __post_init__(self):
        _name(self.gateway_id, "gateway_id")
        _name(self.run_id, "run_id")
        _boolean(self.manifest_pinned, "manifest_pinned")
        if self.signal_channel_manifest_hash is not None or self.manifest_pinned:
            _digest(self.signal_channel_manifest_hash, "manifest")
        if not isinstance(self.base_stations, (list, tuple)) or any(
            not isinstance(b, BaseStationState) or b.gateway_id != self.gateway_id
            for b in self.base_stations
        ):
            raise ValueError("base stations must belong to this gateway")
        stations = tuple(sorted(self.base_stations, key=lambda b: b.base_station_id))
        names = {b.base_station_id for b in stations}
        if len(names) != len(stations):
            raise ValueError("duplicate base_station_id")
        planned = _mapping(self.planned_tasks, "planned_tasks")
        exclusive = _identifiers(self.exclusive_stations, "exclusive_stations")
        if (
            any(_name(b, "planned station") not in names for b in planned.values())
            or not exclusive <= names
        ):
            raise ValueError("unknown reserved station")
        counts = Counter(planned.values())
        for b in stations:
            count = counts[b.base_station_id]
            if count > b.queue_depth or (b.base_station_id in exclusive and count != 1):
                raise ValueError("inconsistent reservation count")
        object.__setattr__(self, "planned_tasks", MappingProxyType(planned))
        object.__setattr__(self, "exclusive_stations", exclusive)
        object.__setattr__(self, "base_stations", stations)

    def to_snapshot(self) -> dict[str, Any]:
        """Return a detached JSON-safe snapshot, with keys ordered for hashing."""
        return _plain(self)

    @classmethod
    def from_snapshot(cls, snapshot: dict[str, Any], *, expected_sha256: str) -> GatewayState:
        """Validate a persisted state against a digest kept outside the snapshot."""
        pin = _digest(expected_sha256, "state")
        try:
            if not isinstance(snapshot, dict) or not isinstance(
                snapshot.get("base_stations"), list
            ):
                raise ValueError("invalid gateway snapshot")
            stations = tuple(BaseStationState(**row) for row in snapshot["base_stations"])
            restored = cls(**dict(snapshot, base_stations=stations))
            if restored.state_sha256 != pin or _canonical(restored.to_snapshot()) != _canonical(
                snapshot
            ):
                raise ValueError("state snapshot digest or representation mismatch")
        except (TypeError, OverflowError, RecursionError) as exc:
            raise ValueError("invalid gateway snapshot") from exc
        return restored

    @property
    def state_sha256(self):
        return _stable_hash(self)


def _reservation(b, task, occupied, exclusive):
    # Treat decimal fractions as entered. Positive costs must advance the
    # represented load so an underflow cannot reserve unbounded free slots.
    projected = Fraction(str(b.cpu_load)) + Fraction(str(task.estimated_cost))
    reasons = []
    if not b.available:
        reasons.append("station_unavailable")
    if not (task.required_capabilities | {task.task_type}) <= b.capabilities:
        reasons.append("missing_capability")
    if b.base_station_id in exclusive or (task.exclusive and b.base_station_id in occupied):
        reasons.append("exclusive_conflict")
    if projected > 1 or float(projected) <= b.cpu_load:
        reasons.append("cpu_capacity")
    if b.queue_depth >= (b.max_queue_depth if b.max_queue_depth is not None else 2**53 - 1):
        reasons.append("queue_capacity")
    if b.battery_fraction == 0:
        reasons.append("battery_empty")
    rx = task.receiver_id
    if rx not in b.quality_db:
        reasons.append("missing_quality")
    elif b.quality_source[rx] == "evm_rms_proxy_db" and not task.allow_evm_proxy:
        reasons.append("proxy_disallowed")
    elif b.quality_db[rx] < task.min_sinr_db:
        reasons.append("quality_below_threshold")
    if rx not in b.estimated_latency_ms:
        reasons.append("missing_latency")
    elif b.estimated_latency_ms[rx] > task.max_latency_ms:
        reasons.append("latency_exceeded")
    return float(projected), reasons


def _score(b, task):
    rx = task.receiver_id
    quality = b.quality_db[rx]
    latency = b.estimated_latency_ms[rx]
    load_penalty = 0.55 * b.cpu_load + 0.05 * b.queue_depth
    energy_penalty = 0.3 * (1 - b.battery_fraction)
    quality_reward = 0.04 * quality - 0.04 * task.min_sinr_db
    latency_reward = (task.max_latency_ms - latency) / max(task.max_latency_ms, 1.0)
    score = (
        quality_reward + 0.5 * latency_reward - load_penalty - energy_penalty - task.estimated_cost
    )
    label = "EVM proxy" if b.quality_source[rx] == "evm_rms_proxy_db" else "reported SINR"
    return score, [
        f"{label} {quality:.2f} dB",
        f"latency {latency:.2f} ms",
        f"load {b.cpu_load:.2f}",
    ]


def _plan(state, tasks):
    if (
        not isinstance(state, GatewayState)
        or not isinstance(tasks, (tuple, list))
        or any(not isinstance(t, TaskRequest) for t in tasks)
    ):
        raise ValueError("expected a GatewayState and a sequence of TaskRequest")
    ordered = sorted(tasks, key=lambda t: (-t.priority, t.task_id))
    ids = {t.task_id for t in ordered}
    if len(ids) != len(ordered) or not ids.isdisjoint(state.planned_tasks):
        raise ValueError("duplicate or already reserved task_id")
    stations = {b.base_station_id: b for b in state.base_stations}
    planned = dict(state.planned_tasks)
    occupied = set(planned.values())
    exclusive = set(state.exclusive_stations)
    assignments, rejected = [], []
    for task in ordered:
        candidates = []
        failures = {}
        rx = task.receiver_id
        for name, b in stations.items():
            load, errors = _reservation(b, task, occupied, exclusive)
            if errors:
                failures[name] = errors
                continue
            score, reasons = _score(b, task)
            # Do not rank a proxy above a feasible explicitly reported link.
            rank = (b.quality_source[rx] == "reported_sinr_db", score, name)
            candidates.append((rank, b, load, reasons))
        if not candidates:
            rejected.append(
                dict(task_id=task.task_id, reason="no_feasible_base_station", by_station=failures)
            )
            continue
        (_, score, name), b, load, reasons = max(candidates, key=lambda row: row[0])
        stations[name] = replace(b, cpu_load=load, queue_depth=b.queue_depth + 1)
        planned[task.task_id] = name
        occupied.add(name)
        if task.exclusive:
            exclusive.add(name)
        assignments.append(
            dict(
                task_id=task.task_id,
                task_type=task.task_type,
                base_station_id=name,
                gateway_id=b.gateway_id,
                receiver_id=rx,
                score=score,
                reasons=reasons,
                state="planned",
                quality_source=b.quality_source[rx],
                quality_db=b.quality_db[rx],
                estimated_latency_ms=b.estimated_latency_ms[rx],
                exclusive=task.exclusive,
                cpu_load_before=b.cpu_load,
                cpu_load_after=load,
                queue_depth_after=b.queue_depth + 1,
            )
        )
    after = replace(
        state,
        base_stations=tuple(stations.values()),
        planned_tasks=planned,
        exclusive_stations=frozenset(exclusive),
    )
    snapshot = dict(
        schema_version="deeptelecom-allocation-v1",
        gateway_id=state.gateway_id,
        run_id=state.run_id,
        assignments=assignments,
        rejected=rejected,
        signal_channel_manifest_hash=state.signal_channel_manifest_hash,
        manifest_pinned=state.manifest_pinned,
        physical_validation="unvalidated",
        state_sha256=state.state_sha256,
        tasks_sha256=_stable_hash(ordered),
        next_state_sha256=after.state_sha256,
    )
    return {**snapshot, "rollback_point": _stable_hash(snapshot)}, after


def allocate_tasks(state: GatewayState, tasks: list[TaskRequest]) -> dict[str, Any]:
    """Plan a batch without mutation, physical dispatch or external side effects."""
    return _plan(state, tasks)[0]


def _verified(state, tasks, decision, expected_sha256):
    trusted, after = _plan(state, tasks)
    if (
        expected_sha256 is not None
        and _digest(expected_sha256, "allocation") != trusted["rollback_point"]
    ):
        raise ValueError("unexpected allocation digest")
    try:
        equal = _canonical(decision) == _canonical(trusted)
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ValueError("invalid allocation JSON") from exc
    if not equal:
        raise ValueError("allocation differs from trusted state and tasks")
    return after


def verify_allocation(
    state: GatewayState,
    tasks: list[TaskRequest],
    decision: dict,
    *,
    expected_sha256: str | None = None,
) -> bool:
    """Recompute every action from the caller's trusted state and task list."""
    _verified(state, tasks, decision, expected_sha256)
    return True


def apply_allocation(
    state: GatewayState,
    tasks: list[TaskRequest],
    decision: dict,
    *,
    expected_sha256: str | None = None,
) -> GatewayState:
    """Return the new immutable reservation state. Reusing it rejects duplicate tasks."""
    return _verified(state, tasks, decision, expected_sha256)


def rollback_allocation(
    current: GatewayState,
    previous: GatewayState,
    tasks: list[TaskRequest],
    decision: dict,
    *,
    expected_sha256: str | None = None,
) -> GatewayState:
    """Undo only the immediately preceding reservation against its trusted pre-state."""
    after = _verified(previous, tasks, decision, expected_sha256)
    if not isinstance(current, GatewayState) or after.state_sha256 != current.state_sha256:
        raise ValueError("rollback refused because current state has changed")
    return previous
