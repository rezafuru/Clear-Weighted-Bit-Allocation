import heapq
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

BASE_DEADLINE_CONTACTS = 1
FULL_DEADLINE_CONTACTS = 3
Layer = Literal["base", "refinement"]
IndexFunction = Callable[["LayerState", Layer, int, float, float, int], float]


@dataclass(frozen=True)
class Payload:
    item_id: int
    arrival_contact: int
    base_bytes: int
    refinement_bytes: int
    native_value: float

    @property
    def full_bytes(self) -> int:
        return self.base_bytes + self.refinement_bytes


@dataclass(frozen=True)
class LayerState:
    item_id: int
    arrival_contact: int
    native_value: float
    base_remaining_bytes: int
    refinement_remaining_bytes: int
    base_complete: bool
    full_delivery_feasible: bool = True

    @property
    def base_deadline(self) -> int:
        return self.arrival_contact + BASE_DEADLINE_CONTACTS

    @property
    def full_deadline(self) -> int:
        return self.arrival_contact + FULL_DEADLINE_CONTACTS

    @property
    def full_remaining_bytes(self) -> int:
        if not self.full_delivery_feasible:
            return 0
        return self.base_remaining_bytes + self.refinement_remaining_bytes


@dataclass(frozen=True)
class ContactRecord:
    contact: int
    capacity_bytes: int
    sent_bytes: int
    storage_bytes: int
    base_pressure: float | None
    full_pressure: float | None
    service: tuple[tuple[int, Layer, int, str], ...]
    evictions: tuple[tuple[int, Layer, int], ...]


@dataclass(frozen=True)
class ScheduleTrace:
    contacts: tuple[ContactRecord, ...]
    base_contact_by_item: dict[int, int]
    full_contact_by_item: dict[int, int]
    evicted_base_items: tuple[int, ...]
    evicted_refinement_items: tuple[int, ...]
    storage_high_water_bytes: int


def deadline_pressures(states: Sequence[LayerState], contact: int) -> tuple[float, float]:
    if type(contact) is not int or contact < 0:
        raise ValueError("contact must be a nonnegative integer")
    base_pressure = 0.0
    full_pressure = 0.0
    for state in states:
        if type(state.full_delivery_feasible) is not bool:
            raise ValueError("full-delivery feasibility must be boolean")
        if state.base_remaining_bytes > 0 and contact <= state.base_deadline:
            base_pressure += state.base_remaining_bytes / (state.base_deadline - contact + 1)
        if state.full_remaining_bytes > 0 and contact <= state.full_deadline:
            full_pressure += state.full_remaining_bytes / (state.full_deadline - contact + 1)
    return base_pressure, full_pressure


def deadline_weight(
    state: LayerState,
    layer: Layer,
    contact: int,
    base_pressure: float,
    full_pressure: float,
) -> float:
    if layer not in ("base", "refinement"):
        raise ValueError(f"unknown layer: {layer}")
    if type(contact) is not int or contact < 0:
        raise ValueError("contact must be a nonnegative integer")
    if any(
        isinstance(value, bool) or not math.isfinite(float(value)) or float(value) < 0.0
        for value in (base_pressure, full_pressure)
    ):
        raise ValueError("pressures must be finite and nonnegative")
    full_term = 0.0
    if state.full_remaining_bytes > 0 and contact <= state.full_deadline:
        full_term = (
            state.native_value / state.full_remaining_bytes * full_pressure / (state.full_deadline - contact + 1)
        )
    if layer == "refinement":
        return full_term
    base_term = 0.0
    if state.base_remaining_bytes > 0 and contact <= state.base_deadline:
        base_term = (
            state.native_value / state.base_remaining_bytes * base_pressure / (state.base_deadline - contact + 1)
        )
    return base_term + full_term


def _validate(payloads: Sequence[Payload], capacities: Sequence[int], storage_limit_bytes: int) -> None:
    if any(type(capacity) is not int or capacity < 0 for capacity in capacities):
        raise ValueError("contact capacities must be nonnegative integers")
    ids = [payload.item_id for payload in payloads]
    if any(type(item_id) is not int or item_id < 0 for item_id in ids):
        raise ValueError("item IDs must be nonnegative integers")
    if len(set(ids)) != len(ids):
        raise ValueError("item IDs must be unique")
    for payload in payloads:
        if type(payload.arrival_contact) is not int or payload.arrival_contact < 0:
            raise ValueError("arrivals must be nonnegative integers")
        if (
            type(payload.base_bytes) is not int
            or payload.base_bytes < 0
            or type(payload.refinement_bytes) is not int
            or payload.refinement_bytes < 0
        ):
            raise ValueError("layer sizes must be nonnegative integers")
        if (
            isinstance(payload.native_value, bool)
            or not math.isfinite(float(payload.native_value))
            or payload.native_value < 0.0
        ):
            raise ValueError("native values must be finite and nonnegative")
    if type(storage_limit_bytes) is not int or storage_limit_bytes < 0:
        raise ValueError("storage limit must be a nonnegative integer")


def _schedule_indexed(
    payloads: Sequence[Payload],
    capacities: Sequence[int],
    storage_limit_bytes: int,
    index_function: IndexFunction,
) -> ScheduleTrace:
    _validate(payloads, capacities, storage_limit_bytes)
    ordered = sorted(payloads, key=lambda payload: (payload.arrival_contact, payload.item_id))
    by_id = {payload.item_id: payload for payload in ordered}
    arrivals: dict[int, list[Payload]] = {}
    for payload in ordered:
        arrivals.setdefault(payload.arrival_contact, []).append(payload)

    base_remaining: dict[int, int] = {}
    refinement_remaining: dict[int, int] = {}
    active: set[int] = set()
    base_complete: set[int] = set()
    refinement_complete: set[int] = set()
    base_evicted: set[int] = set()
    refinement_evicted: set[int] = set()
    base_contacts: dict[int, int] = {}
    full_contacts: dict[int, int] = {}
    records: list[ContactRecord] = []
    stored = 0
    high_water = 0

    def density(item_id: int, residual: int) -> float:
        return by_id[item_id].native_value / max(residual, 1)

    def state(item_id: int) -> LayerState:
        payload = by_id[item_id]
        return LayerState(
            item_id=item_id,
            arrival_contact=payload.arrival_contact,
            native_value=payload.native_value,
            base_remaining_bytes=base_remaining.get(item_id, 0),
            refinement_remaining_bytes=refinement_remaining.get(item_id, 0),
            base_complete=item_id in base_complete,
            full_delivery_feasible=item_id not in base_evicted and item_id not in refinement_evicted,
        )

    def evict() -> list[tuple[int, Layer, int]]:
        nonlocal stored
        removed: list[tuple[int, Layer, int]] = []
        refinements = [
            (density(item_id, refinement_remaining[item_id]), by_id[item_id].arrival_contact, item_id)
            for item_id in active
            if refinement_remaining.get(item_id, 0) > 0 and item_id not in refinement_evicted
        ]
        heapq.heapify(refinements)
        while stored > storage_limit_bytes and refinements:
            _value, _arrival, item_id = heapq.heappop(refinements)
            discarded = refinement_remaining[item_id]
            if discarded <= 0 or item_id in refinement_evicted:
                continue
            refinement_remaining[item_id] = 0
            refinement_evicted.add(item_id)
            stored -= discarded
            removed.append((item_id, "refinement", discarded))
            if base_remaining.get(item_id, 0) == 0:
                active.discard(item_id)
        bases = [
            (density(item_id, base_remaining[item_id]), by_id[item_id].arrival_contact, item_id)
            for item_id in active
            if base_remaining.get(item_id, 0) > 0 and item_id not in base_evicted
        ]
        heapq.heapify(bases)
        while stored > storage_limit_bytes and bases:
            _value, _arrival, item_id = heapq.heappop(bases)
            discarded = base_remaining[item_id]
            if discarded <= 0 or item_id in base_evicted:
                continue
            base_remaining[item_id] = 0
            base_evicted.add(item_id)
            stored -= discarded
            removed.append((item_id, "base", discarded))
            refinement = refinement_remaining.get(item_id, 0)
            if refinement > 0:
                refinement_remaining[item_id] = 0
                refinement_evicted.add(item_id)
                stored -= refinement
                removed.append((item_id, "refinement", refinement))
            active.discard(item_id)
        if stored > storage_limit_bytes:
            raise RuntimeError("storage eviction could not satisfy the limit")
        return removed

    def layer_deadline(item_id: int, layer: Layer) -> int:
        offset = BASE_DEADLINE_CONTACTS if layer == "base" else FULL_DEADLINE_CONTACTS
        return by_id[item_id].arrival_contact + offset

    def active_deadline(item_id: int, layer: Layer, contact: int) -> int:
        deadline = layer_deadline(item_id, layer)
        if layer == "base" and contact > deadline:
            return by_id[item_id].arrival_contact + FULL_DEADLINE_CONTACTS
        return deadline

    for contact, capacity in enumerate(capacities):
        for payload in arrivals.get(contact, ()):
            base_remaining[payload.item_id] = payload.base_bytes
            refinement_remaining[payload.item_id] = payload.refinement_bytes
            stored += payload.full_bytes
            if payload.full_bytes > 0:
                active.add(payload.item_id)
        evictions = evict()
        high_water = max(high_water, stored)
        remaining_capacity = capacity
        service: list[tuple[int, Layer, int, str]] = []
        base_pressure: float | None = None
        full_pressure: float | None = None

        def complete(item_id: int, layer: Layer, phase: str, heap: list[Any]) -> None:
            if layer == "base":
                base_complete.add(item_id)
                base_contacts[item_id] = contact
                refinement = refinement_remaining.get(item_id, 0)
                if refinement > 0 and item_id not in refinement_evicted:
                    if phase == "positive":
                        push_positive(item_id, "refinement", heap)
                    else:
                        push_expired(item_id, "refinement", heap)
                elif item_id not in refinement_evicted:
                    refinement_complete.add(item_id)
                    full_contacts[item_id] = contact
                if refinement_remaining.get(item_id, 0) == 0:
                    active.discard(item_id)
            else:
                refinement_complete.add(item_id)
                full_contacts[item_id] = contact
                active.discard(item_id)

        def push_positive(item_id: int, layer: Layer, heap: list[Any]) -> None:
            current = state(item_id)
            residual = current.base_remaining_bytes if layer == "base" else current.refinement_remaining_bytes
            if residual <= 0 or base_pressure is None or full_pressure is None:
                return
            weight = index_function(current, layer, contact, base_pressure, full_pressure, len(capacities))
            if weight <= 0.0:
                return
            heapq.heappush(
                heap,
                (
                    -weight,
                    active_deadline(item_id, layer, contact),
                    by_id[item_id].arrival_contact,
                    0 if layer == "base" else 1,
                    item_id,
                    layer,
                ),
            )

        def push_expired(item_id: int, layer: Layer, heap: list[Any]) -> None:
            residual = base_remaining[item_id] if layer == "base" else refinement_remaining[item_id]
            if residual <= 0 or contact <= layer_deadline(item_id, layer):
                return
            heapq.heappush(
                heap,
                (
                    -density(item_id, residual),
                    by_id[item_id].arrival_contact,
                    0 if layer == "base" else 1,
                    item_id,
                    layer,
                ),
            )

        def serve(heap: list[Any], phase: str) -> None:
            nonlocal remaining_capacity, stored
            while remaining_capacity > 0 and heap:
                entry = heapq.heappop(heap)
                item_id, layer = entry[-2:]
                residual = base_remaining[item_id] if layer == "base" else refinement_remaining[item_id]
                if (
                    residual <= 0
                    or item_id in base_evicted
                    or (layer == "refinement" and (item_id not in base_complete or item_id in refinement_evicted))
                ):
                    continue
                sent = min(residual, remaining_capacity)
                remaining_capacity -= sent
                stored -= sent
                if layer == "base":
                    base_remaining[item_id] -= sent
                else:
                    refinement_remaining[item_id] -= sent
                service.append((item_id, layer, sent, phase))
                if sent == residual:
                    complete(item_id, layer, phase, heap)

        if capacity > 0:
            base_pressure, full_pressure = deadline_pressures(
                tuple(state(item_id) for item_id in sorted(active)),
                contact,
            )
            positive: list[Any] = []
            for item_id in sorted(active):
                if base_remaining.get(item_id, 0) > 0 and item_id not in base_evicted:
                    push_positive(item_id, "base", positive)
            for item_id in sorted(active):
                if (
                    refinement_remaining.get(item_id, 0) > 0
                    and item_id in base_complete
                    and item_id not in refinement_evicted
                ):
                    push_positive(item_id, "refinement", positive)
            serve(positive, "positive")
            if remaining_capacity > 0:
                expired: list[Any] = []
                for item_id in sorted(active):
                    if base_remaining.get(item_id, 0) > 0 and item_id not in base_evicted:
                        push_expired(item_id, "base", expired)
                for item_id in sorted(active):
                    if (
                        refinement_remaining.get(item_id, 0) > 0
                        and item_id in base_complete
                        and item_id not in refinement_evicted
                    ):
                        push_expired(item_id, "refinement", expired)
                serve(expired, "expired")
        records.append(
            ContactRecord(
                contact=contact,
                capacity_bytes=capacity,
                sent_bytes=capacity - remaining_capacity,
                storage_bytes=stored,
                base_pressure=base_pressure,
                full_pressure=full_pressure,
                service=tuple(service),
                evictions=tuple(evictions),
            )
        )
    return ScheduleTrace(
        contacts=tuple(records),
        base_contact_by_item=base_contacts,
        full_contact_by_item=full_contacts,
        evicted_base_items=tuple(sorted(base_evicted)),
        evicted_refinement_items=tuple(sorted(refinement_evicted)),
        storage_high_water_bytes=high_water,
    )


def _dpmw_index(
    state: LayerState,
    layer: Layer,
    contact: int,
    base_pressure: float,
    full_pressure: float,
    contacts: int,
) -> float:
    del contacts
    return deadline_weight(state, layer, contact, base_pressure, full_pressure)


def _reference_index(policy: str) -> IndexFunction:
    if policy not in {
        "edf_native_density",
        "native_value",
        "full_chain_value_density",
        "full_chain_density_deadline_slack",
        "local_two_deadline_pressure",
    }:
        raise ValueError(f"unknown reference policy: {policy}")

    def index(
        state: LayerState,
        layer: Layer,
        contact: int,
        base_pressure: float,
        full_pressure: float,
        contacts: int,
    ) -> float:
        del base_pressure, full_pressure
        residual = state.base_remaining_bytes if layer == "base" else state.refinement_remaining_bytes
        deadline = state.base_deadline if layer == "base" and contact <= state.base_deadline else state.full_deadline
        if residual <= 0 or contact > deadline:
            return 0.0
        slack = deadline - contact + 1
        if policy == "edf_native_density":
            density = state.native_value / residual
            return float(contacts + FULL_DEADLINE_CONTACTS + 1 - deadline) + density / (1.0 + density)
        if policy == "native_value":
            return state.native_value
        if policy == "full_chain_value_density":
            return state.native_value / max(state.base_remaining_bytes + state.refinement_remaining_bytes, 1)
        if policy == "full_chain_density_deadline_slack":
            return state.native_value / max(state.base_remaining_bytes + state.refinement_remaining_bytes, 1) / slack
        if policy != "local_two_deadline_pressure":
            raise ValueError(f"unknown reference policy: {policy}")
        full_term = 0.0
        if state.full_remaining_bytes > 0 and contact <= state.full_deadline:
            full_term = state.native_value / state.full_remaining_bytes / (state.full_deadline - contact + 1)
        if layer == "refinement":
            return full_term
        base_term = 0.0
        if state.base_remaining_bytes > 0 and contact <= state.base_deadline:
            base_term = state.native_value / state.base_remaining_bytes / (state.base_deadline - contact + 1)
        return base_term + full_term

    return index


def schedule_dpmw(
    payloads: Sequence[Payload],
    capacities: Sequence[int],
    storage_limit_bytes: int,
) -> ScheduleTrace:
    return _schedule_indexed(payloads, capacities, storage_limit_bytes, _dpmw_index)


def schedule_reference(
    payloads: Sequence[Payload],
    capacities: Sequence[int],
    storage_limit_bytes: int,
    policy: str,
) -> ScheduleTrace:
    return _schedule_indexed(payloads, capacities, storage_limit_bytes, _reference_index(policy))


def _schedule_baseline(
    payloads: Sequence[Payload],
    capacities: Sequence[int],
    storage_limit_bytes: int,
    base_value_slack: float | None,
    *,
    progressive: bool = True,
    semantic_priority: bool = True,
    interleave_deadlines: bool = True,
    deterministic_uniform_tiebreak: bool = False,
    milp_time_limit_seconds: float | None = 5.0,
    milp_reported_gap_tolerance: float = 0.0,
) -> ScheduleTrace:
    _validate(payloads, capacities, storage_limit_bytes)
    ordered = sorted(payloads, key=lambda payload: (payload.arrival_contact, payload.item_id))
    by_id = {payload.item_id: payload for payload in ordered}
    base_remaining: dict[int, int] = {}
    refinement_remaining: dict[int, int] = {}
    base_complete: set[int] = set()
    refinement_complete: set[int] = set()
    base_evicted: set[int] = set()
    refinement_evicted: set[int] = set()
    base_contacts: dict[int, int] = {}
    full_contacts: dict[int, int] = {}
    records: list[ContactRecord] = []
    high_water = 0

    def stored_bytes() -> int:
        return sum(base_remaining.values()) + sum(refinement_remaining.values())

    def density(item_id: int, residual: int) -> float:
        return by_id[item_id].native_value / max(residual, 1)

    def evict() -> list[tuple[int, Layer, int]]:
        removed: list[tuple[int, Layer, int]] = []
        while stored_bytes() > storage_limit_bytes:
            refinements = [
                item_id
                for item_id, remaining in refinement_remaining.items()
                if remaining > 0 and item_id not in refinement_evicted
            ]
            if refinements:
                item_id = min(
                    refinements,
                    key=lambda candidate: (
                        density(candidate, refinement_remaining[candidate]),
                        by_id[candidate].arrival_contact,
                        candidate,
                    ),
                )
                discarded = refinement_remaining[item_id]
                refinement_remaining[item_id] = 0
                refinement_evicted.add(item_id)
                removed.append((item_id, "refinement", discarded))
                continue
            bases = [
                item_id
                for item_id, remaining in base_remaining.items()
                if remaining > 0 and item_id not in base_evicted
            ]
            if not bases:
                raise RuntimeError("storage eviction could not satisfy the limit")
            item_id = min(
                bases,
                key=lambda candidate: (
                    density(candidate, base_remaining[candidate]),
                    by_id[candidate].arrival_contact,
                    candidate,
                ),
            )
            discarded = base_remaining[item_id]
            base_remaining[item_id] = 0
            base_evicted.add(item_id)
            removed.append((item_id, "base", discarded))
            refinement = refinement_remaining.get(item_id, 0)
            if refinement > 0:
                refinement_remaining[item_id] = 0
                refinement_evicted.add(item_id)
                removed.append((item_id, "refinement", refinement))
        return removed

    def rank(item_id: int, layer: Layer, contact: int) -> tuple[Any, ...]:
        payload = by_id[item_id]
        deadline = payload.arrival_contact + (BASE_DEADLINE_CONTACTS if layer == "base" else FULL_DEADLINE_CONTACTS)
        residual = base_remaining[item_id] if layer == "base" else refinement_remaining[item_id]
        layer_order = 0 if layer == "base" else 1
        if interleave_deadlines:
            due = deadline <= contact
            phase = layer_order if due else 2 + layer_order
        else:
            phase = layer_order
        if semantic_priority:
            return phase, deadline, -density(item_id, residual), payload.arrival_contact, item_id
        return phase, deadline, payload.arrival_contact, item_id

    def uniform_lexicographic_selection(
        candidates: Sequence[tuple[int, Layer]],
        capacity: int,
        *,
        required_bases: int,
        required_refinements: int,
    ) -> list[tuple[int, Layer]]:
        ordered_candidates = sorted(
            candidates,
            key=lambda candidate: (
                by_id[candidate[0]].arrival_contact,
                candidate[0],
                0 if candidate[1] == "base" else 1,
            ),
        )

        def size(candidate: tuple[int, Layer]) -> int:
            item_id, layer = candidate
            return base_remaining[item_id] if layer == "base" else refinement_remaining[item_id]

        def minimum_required_cost(
            remaining_candidates: Sequence[tuple[int, Layer]],
            bases: int,
            refinements: int,
        ) -> int | None:
            base_sizes = sorted(size(candidate) for candidate in remaining_candidates if candidate[1] == "base")
            refinement_sizes = sorted(
                size(candidate) for candidate in remaining_candidates if candidate[1] == "refinement"
            )
            if len(base_sizes) < bases or len(refinement_sizes) < refinements:
                return None
            return sum(base_sizes[:bases]) + sum(refinement_sizes[:refinements])

        selected: list[tuple[int, Layer]] = []
        remaining_capacity = capacity
        bases_needed = required_bases
        refinements_needed = required_refinements
        for index, candidate in enumerate(ordered_candidates):
            candidate_size = size(candidate)
            next_bases = max(0, bases_needed - int(candidate[1] == "base"))
            next_refinements = refinements_needed - int(candidate[1] == "refinement")
            if next_refinements < 0 or candidate_size > remaining_capacity:
                continue
            required_cost = minimum_required_cost(
                ordered_candidates[index + 1 :],
                next_bases,
                next_refinements,
            )
            if required_cost is None or candidate_size + required_cost > remaining_capacity:
                continue
            selected.append(candidate)
            remaining_capacity -= candidate_size
            bases_needed = next_bases
            refinements_needed = next_refinements
        if bases_needed > 0 or refinements_needed != 0:
            raise RuntimeError("uniform lexicographic tie-break lost a primary optimum")
        return selected

    def optimized_due(contact: int, capacity: int) -> list[tuple[int, Layer]]:
        if base_value_slack is None or capacity <= 0:
            return []
        import numpy as np
        from scipy.optimize import Bounds, LinearConstraint, milp

        options = {"mip_rel_gap": 0.0}
        if milp_time_limit_seconds is not None:
            options["time_limit"] = float(milp_time_limit_seconds)

        def exact_result(result: Any) -> bool:
            try:
                gap = float(result.mip_gap)
            except (AttributeError, TypeError, ValueError):
                return False
            return (
                bool(result.success)
                and result.x is not None
                and result.status == 0
                and math.isfinite(gap)
                and 0.0 <= gap <= milp_reported_gap_tolerance
            )

        due_bases = [
            item_id
            for item_id, remaining in base_remaining.items()
            if remaining > 0
            and item_id not in base_evicted
            and by_id[item_id].arrival_contact + BASE_DEADLINE_CONTACTS <= contact
        ]
        due_refinements = [
            item_id
            for item_id, remaining in refinement_remaining.items()
            if remaining > 0
            and item_id in base_complete
            and item_id not in refinement_evicted
            and by_id[item_id].arrival_contact + FULL_DEADLINE_CONTACTS <= contact
        ]
        if not due_bases and not due_refinements:
            return []
        if due_bases:
            base_sizes = np.asarray([base_remaining[item_id] for item_id in due_bases], dtype=np.float64)
            base_values = np.asarray([by_id[item_id].native_value for item_id in due_bases], dtype=np.float64)
            first = milp(
                c=-base_values,
                integrality=np.ones(len(due_bases)),
                bounds=Bounds(0.0, 1.0),
                constraints=LinearConstraint(base_sizes[None, :], -np.inf, capacity),
                options=dict(options),
            )
            if not exact_result(first):
                raise RuntimeError(f"base-stage MILP did not reach an exact optimum: {first.message}")
            best_base_value = float(base_values @ np.rint(first.x))
        else:
            base_values = np.empty(0)
            best_base_value = 0.0
        candidates: list[tuple[int, Layer]] = [(item_id, "base") for item_id in due_bases]
        candidates.extend((item_id, "refinement") for item_id in due_refinements)
        sizes = np.asarray(
            [
                base_remaining[item_id] if layer == "base" else refinement_remaining[item_id]
                for item_id, layer in candidates
            ],
            dtype=np.float64,
        )
        objective = -np.asarray(
            [by_id[item_id].native_value if layer == "refinement" else 0.0 for item_id, layer in candidates],
            dtype=np.float64,
        )
        constraints = [LinearConstraint(sizes[None, :], -np.inf, capacity)]
        if due_bases and best_base_value > 0.0:
            row = np.concatenate((base_values, np.zeros(len(due_refinements))))
            constraints.append(LinearConstraint(row[None, :], (1.0 - base_value_slack) * best_base_value, np.inf))
        second = milp(
            c=objective,
            integrality=np.ones(len(candidates)),
            bounds=Bounds(0.0, 1.0),
            constraints=constraints,
            options=dict(options),
        )
        if not exact_result(second):
            raise RuntimeError(f"refinement-stage MILP did not reach an exact optimum: {second.message}")
        selected = [candidate for candidate, chosen in zip(candidates, second.x, strict=True) if chosen >= 0.5]
        if deterministic_uniform_tiebreak:
            best_base_count = round(best_base_value)
            uniform_lexicographic_selection(
                [(item_id, "base") for item_id in due_bases],
                capacity,
                required_bases=best_base_count,
                required_refinements=0,
            )
            required_base_count = math.ceil((1.0 - base_value_slack) * best_base_count - 1.0e-12)
            best_refinement_count = round(-float(second.fun))
            selected = uniform_lexicographic_selection(
                candidates,
                capacity,
                required_bases=required_base_count,
                required_refinements=best_refinement_count,
            )
        return sorted(selected, key=lambda candidate: rank(candidate[0], candidate[1], contact))

    for contact, capacity in enumerate(capacities):
        for payload in ordered:
            if payload.arrival_contact == contact:
                base_remaining[payload.item_id] = payload.base_bytes if progressive else payload.full_bytes
                refinement_remaining[payload.item_id] = payload.refinement_bytes if progressive else 0
        evictions = evict()
        high_water = max(high_water, stored_bytes())
        remaining_capacity = capacity
        service: list[tuple[int, Layer, int, str]] = []

        def finish(item_id: int, layer: Layer) -> None:
            if layer == "base":
                base_complete.add(item_id)
                base_contacts[item_id] = contact
                if not progressive:
                    refinement_complete.add(item_id)
                    full_contacts[item_id] = contact
            else:
                refinement_complete.add(item_id)
                full_contacts[item_id] = contact

        for item_id, layer in optimized_due(contact, remaining_capacity):
            residual = base_remaining[item_id] if layer == "base" else refinement_remaining[item_id]
            if residual <= 0 or residual > remaining_capacity:
                continue
            remaining_capacity -= residual
            if layer == "base":
                base_remaining[item_id] = 0
            else:
                refinement_remaining[item_id] = 0
            service.append((item_id, layer, residual, "optimized"))
            finish(item_id, layer)
        while remaining_capacity > 0:
            candidates: list[tuple[int, Layer]] = [
                (item_id, "base")
                for item_id, remaining in base_remaining.items()
                if remaining > 0 and item_id not in base_evicted
            ]
            if progressive:
                candidates.extend(
                    (item_id, "refinement")
                    for item_id, remaining in refinement_remaining.items()
                    if remaining > 0 and item_id in base_complete and item_id not in refinement_evicted
                )
            if not candidates:
                break
            item_id, layer = min(candidates, key=lambda candidate: rank(candidate[0], candidate[1], contact))
            residual = base_remaining[item_id] if layer == "base" else refinement_remaining[item_id]
            sent = min(residual, remaining_capacity)
            remaining_capacity -= sent
            if layer == "base":
                base_remaining[item_id] -= sent
                finished = base_remaining[item_id] == 0
            else:
                refinement_remaining[item_id] -= sent
                finished = refinement_remaining[item_id] == 0
            service.append((item_id, layer, sent, "ranked"))
            if finished:
                finish(item_id, layer)
        records.append(
            ContactRecord(
                contact=contact,
                capacity_bytes=capacity,
                sent_bytes=capacity - remaining_capacity,
                storage_bytes=stored_bytes(),
                base_pressure=None,
                full_pressure=None,
                service=tuple(service),
                evictions=tuple(evictions),
            )
        )
    return ScheduleTrace(
        contacts=tuple(records),
        base_contact_by_item=base_contacts,
        full_contact_by_item=full_contacts,
        evicted_base_items=tuple(sorted(base_evicted)),
        evicted_refinement_items=tuple(sorted(refinement_evicted)),
        storage_high_water_bytes=high_water,
    )


def schedule_deadline_interleave(
    payloads: Sequence[Payload],
    capacities: Sequence[int],
    storage_limit_bytes: int,
) -> ScheduleTrace:
    return _schedule_baseline(payloads, capacities, storage_limit_bytes, None)


def schedule_fixed_two_stage(
    payloads: Sequence[Payload],
    capacities: Sequence[int],
    storage_limit_bytes: int,
    base_value_slack: float = 0.01,
) -> ScheduleTrace:
    if not 0.0 <= base_value_slack < 1.0:
        raise ValueError("base value slack must lie in [0, 1)")
    return _schedule_baseline(
        payloads,
        capacities,
        storage_limit_bytes,
        base_value_slack,
        milp_time_limit_seconds=None,
        milp_reported_gap_tolerance=1.0e-8,
    )


def schedule_ranked_atomic(
    payloads: Sequence[Payload],
    capacities: Sequence[int],
    storage_limit_bytes: int,
) -> ScheduleTrace:
    if any(payload.refinement_bytes != 0 for payload in payloads):
        raise ValueError("atomic payloads must have zero refinement bytes")
    return _schedule_baseline(
        payloads,
        capacities,
        storage_limit_bytes,
        None,
        progressive=False,
        interleave_deadlines=False,
    )


def schedule_fixed_two_stage_uniform(
    payloads: Sequence[Payload],
    capacities: Sequence[int],
    storage_limit_bytes: int,
) -> ScheduleTrace:
    if any(payload.native_value != 1.0 for payload in payloads):
        raise ValueError("uniform scheduler values must equal one")
    return _schedule_baseline(
        payloads,
        capacities,
        storage_limit_bytes,
        0.01,
        semantic_priority=False,
        deterministic_uniform_tiebreak=True,
        milp_time_limit_seconds=None,
        milp_reported_gap_tolerance=1.0e-8,
    )


def schedule_progressive_fifo(
    payloads: Sequence[Payload],
    capacities: Sequence[int],
    storage_limit_bytes: int,
) -> ScheduleTrace:
    if any(payload.native_value != 1.0 for payload in payloads):
        raise ValueError("FIFO scheduler values must equal one")
    return _schedule_baseline(
        payloads,
        capacities,
        storage_limit_bytes,
        None,
        semantic_priority=False,
        interleave_deadlines=False,
    )
