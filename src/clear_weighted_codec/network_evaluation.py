import csv
import hashlib
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any

from clear_weighted_codec.scheduling import (
    BASE_DEADLINE_CONTACTS,
    FULL_DEADLINE_CONTACTS,
    Payload,
    ScheduleTrace,
    schedule_deadline_interleave,
    schedule_dpmw,
    schedule_fixed_two_stage,
)

SCHEDULERS = {
    "dpmw": schedule_dpmw,
    "fixed_two_stage": schedule_fixed_two_stage,
    "deadline_interleave": schedule_deadline_interleave,
}
IMAGE_PIXELS = 256 * 256


def _root(config: dict[str, Any], value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else Path(config["_project_root"]) / path


def _registered_trace(config: dict[str, Any], path_value: Any, expected: Any, label: str) -> tuple[Path, str]:
    if not path_value or not isinstance(expected, str) or len(expected) != 64:
        raise ValueError(f"network.{label}_input and network.{label}_sha256 are required")
    path = _root(config, str(path_value))
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"registered {label} trace digest differs")
    return path, actual


def _finite(row: dict[str, str], field: str) -> float:
    try:
        value = float(row[field])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"workload row has no numeric {field}") from error
    if not math.isfinite(value):
        raise ValueError(f"workload {field} must be finite")
    return value


def _tilt_weights(cloud_fractions: list[float], target: float) -> list[float]:
    if not cloud_fractions or not min(cloud_fractions) <= target <= max(cloud_fractions):
        raise ValueError("target cloud fraction lies outside the trace support")
    mean_cloud = statistics.fmean(cloud_fractions)
    left, right = -60.0, 60.0
    weights = [1.0 / len(cloud_fractions)] * len(cloud_fractions)
    for _ in range(100):
        theta = (left + right) / 2.0
        raw = [math.exp(theta * (cloud - mean_cloud)) for cloud in cloud_fractions]
        total = sum(raw)
        weights = [value / total for value in raw]
        achieved = sum(weight * cloud for weight, cloud in zip(weights, cloud_fractions, strict=True))
        if achieved < target:
            left = theta
        else:
            right = theta
    return weights


def _reference_capture_volume(path: Path, arrivals_per_contact: int, target: float) -> int:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("reference trace is empty")
    clouds: list[float] = []
    full_bytes: list[int] = []
    for row in rows:
        clear = _finite(row, "clear_pixels")
        if not 0.0 <= clear <= IMAGE_PIXELS:
            raise ValueError("reference trace clear pixels lie outside the image")
        try:
            base = int(row["base_bytes"])
            refinement = int(row["refinement_bytes"])
            full = int(row.get("full_bytes", base + refinement))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("reference trace contains invalid byte counts") from error
        if base < 0 or refinement < 0 or full != base + refinement:
            raise ValueError("reference trace progressive byte accounting differs")
        clouds.append(1.0 - clear / IMAGE_PIXELS)
        full_bytes.append(full)
    weights = _tilt_weights(clouds, target)
    achieved = sum(weight * cloud for weight, cloud in zip(weights, clouds, strict=True))
    if not math.isclose(achieved, target, rel_tol=0.0, abs_tol=1.0e-9):
        raise ValueError("reference trace cloud tilt differs from the protocol")
    weighted_mean = sum(weight * size for weight, size in zip(weights, full_bytes, strict=True))
    return math.floor(arrivals_per_contact * weighted_mean)


def _validate_protocol(protocol: dict[str, Any]) -> None:
    if (
        int(protocol["arrivals_per_contact"]) != 300
        or float(protocol["target_mean_cloud_fraction"]) != 0.9
        or int(protocol["layer_header_bytes"]) != 16
        or int(protocol["base_deadline_contacts"]) != BASE_DEADLINE_CONTACTS
        or int(protocol["full_deadline_contacts"]) != FULL_DEADLINE_CONTACTS
        or int(protocol["storage_capture_volumes"]) != 3
        or protocol["packet_resumption"] != "byte_offset"
    ):
        raise ValueError("network protocol differs from the registered experiment")


def _payloads(
    path: Path,
    contacts: int,
    arrivals_per_contact: int,
    backlog_seed: int,
    target_cloud_fraction: float,
) -> tuple[list[Payload], dict[int, dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("network trace is empty")
    explicit_arrivals = "arrival_contact" in rows[0]
    if explicit_arrivals:
        sampled = list(range(len(rows)))
    else:
        clear_fractions = [_finite(row, "clear_pixels") / IMAGE_PIXELS for row in rows]
        if any(not 0.0 <= value <= 1.0 for value in clear_fractions):
            raise ValueError("workload clear pixels lie outside the image")
        clouds = [1.0 - value for value in clear_fractions]
        weights = _tilt_weights(clouds, target_cloud_fraction)
        sampled = random.Random(backlog_seed).choices(
            range(len(rows)),
            weights=weights,
            k=contacts * arrivals_per_contact,
        )
    payloads = []
    evaluator = {}
    for position, source_index in enumerate(sampled):
        row = rows[source_index]
        item_id = int(row.get("item_id", position)) if explicit_arrivals else position
        arrival = int(row["arrival_contact"]) if "arrival_contact" in row else item_id // arrivals_per_contact
        payloads.append(
            Payload(
                item_id=item_id,
                arrival_contact=arrival,
                base_bytes=int(row["base_bytes"]),
                refinement_bytes=int(row["refinement_bytes"]),
                native_value=_finite(row, "native_value"),
            )
        )
        evaluator[item_id] = row
    return payloads, evaluator


def _apportion(total: int, weights: list[int]) -> list[int]:
    if (
        total < 0
        or not weights
        or any(type(weight) is not int or weight < 0 for weight in weights)
        or sum(weights) <= 0
    ):
        raise ValueError("capacity apportionment requires nonnegative bytes and positive integer weights")
    weight_sum = sum(weights)
    values = [total * weight // weight_sum for weight in weights]
    residual = total - sum(values)
    order = sorted(range(len(weights)), key=lambda index: (-(total * weights[index] % weight_sum), index))
    for index in order[:residual]:
        values[index] += 1
    return values


def _capacity_trace(network: dict[str, Any], protocol: dict[str, Any]) -> list[int]:
    explicit = [int(value) for value in network.get("capacity_bytes", [])]
    if explicit:
        return explicit
    contacts = int(network["contacts"])
    capture_volume = int(network["reference_capture_volume_bytes"])
    fraction = float(network["capacity_fraction"])
    total_float = fraction * contacts * capture_volume
    total = round(total_float) if abs(total_float - round(total_float)) <= 1.0e-9 else math.floor(total_float)
    physical = [int(value) for value in protocol["physical_contact_shape"]]
    shape = (physical * math.ceil(contacts / len(physical)))[:contacts]
    nominal = _apportion(total, shape)
    event_id = network.get("event")
    if not event_id:
        return nominal
    events = {event["id"]: event for event in protocol["heldout"]["events"]}
    try:
        event = events[event_id]
    except KeyError as error:
        raise ValueError(f"unknown interruption event: {event_id}") from error
    onset = int(event["start_contact"])
    duration = int(event["duration_contacts"])
    stop = onset + duration + 6
    if stop > len(nominal):
        raise ValueError("capacity trace is too short for the interruption recovery window")
    interrupted = list(nominal)
    removed = sum(interrupted[onset : onset + duration])
    interrupted[onset : onset + duration] = [0] * duration
    if event["recovery"] == "capped":
        additions = _apportion(removed, nominal[onset + duration : stop])
        if any(
            addition > baseline for addition, baseline in zip(additions, nominal[onset + duration : stop], strict=True)
        ):
            raise ValueError("registered recovery exceeds the contact debt cap")
        for contact, addition in zip(range(onset + duration, stop), additions, strict=True):
            interrupted[contact] += addition
        matched = nominal
    elif event["recovery"] == "none":
        matched = _apportion(sum(interrupted), nominal)
    else:
        raise ValueError("unknown interruption recovery mode")
    profile = network["profile"]
    if profile == "interrupted":
        return interrupted
    if profile == "matched_control":
        return matched
    raise ValueError(f"unknown capacity profile: {profile}")


def _metrics(
    payloads: list[Payload],
    evaluator: dict[int, dict[str, str]],
    trace: ScheduleTrace,
    capacities: list[int],
) -> dict[str, float]:
    clear_value = {
        payload.item_id: _finite(evaluator[payload.item_id], "clear_pixels")
        if evaluator[payload.item_id].get("clear_pixels")
        else 1.0
        for payload in payloads
    }
    total_clear = sum(clear_value.values())
    base_clear = sum(
        clear_value[payload.item_id]
        for payload in payloads
        if trace.base_contact_by_item.get(payload.item_id, math.inf) <= payload.arrival_contact + BASE_DEADLINE_CONTACTS
    )
    full_clear = sum(
        clear_value[payload.item_id]
        for payload in payloads
        if trace.full_contact_by_item.get(payload.item_id, math.inf) <= payload.arrival_contact + FULL_DEADLINE_CONTACTS
    )
    total_native = sum(payload.native_value for payload in payloads)
    base_native = sum(
        payload.native_value
        for payload in payloads
        if trace.base_contact_by_item.get(payload.item_id, math.inf) <= payload.arrival_contact + BASE_DEADLINE_CONTACTS
    )
    full_native = sum(
        payload.native_value
        for payload in payloads
        if trace.full_contact_by_item.get(payload.item_id, math.inf) <= payload.arrival_contact + FULL_DEADLINE_CONTACTS
    )
    sent = sum(contact.sent_bytes for contact in trace.contacts)
    capacity = sum(capacities)
    return {
        "deadline_base_fraction": base_clear / total_clear if total_clear else 0.0,
        "deadline_full_fraction": full_clear / total_clear if total_clear else 0.0,
        "deadline_base_native_value_fraction": base_native / total_native if total_native else 0.0,
        "deadline_full_native_value_fraction": full_native / total_native if total_native else 0.0,
        "capacity_utilization": sent / capacity if capacity else 0.0,
        "sent_bytes": float(sent),
        "storage_high_water_bytes": float(trace.storage_high_water_bytes),
        "evicted_base_items": float(len(trace.evicted_base_items)),
        "evicted_refinement_items": float(len(trace.evicted_refinement_items)),
    }


def run_network_trace(config: dict[str, Any]) -> dict[str, Any]:
    network = config["network"]
    protocol = config["protocol"]
    _validate_protocol(protocol)
    trace_path, trace_digest = _registered_trace(
        config,
        network.get("trace_input"),
        network.get("trace_sha256"),
        "trace",
    )
    reference_path, reference_digest = _registered_trace(
        config,
        network.get("reference_trace_input"),
        network.get("reference_trace_sha256"),
        "reference_trace",
    )
    capture_volume = _reference_capture_volume(
        reference_path,
        int(protocol["arrivals_per_contact"]),
        float(protocol["target_mean_cloud_fraction"]),
    )
    runtime_network = dict(network)
    runtime_network["reference_capture_volume_bytes"] = capture_volume
    capacities = _capacity_trace(runtime_network, protocol)
    payloads, evaluator = _payloads(
        trace_path,
        len(capacities),
        int(protocol["arrivals_per_contact"]),
        int(network["backlog_seed"]),
        float(protocol["target_mean_cloud_fraction"]),
    )
    scheduler_name = str(network["scheduler"])
    try:
        scheduler = SCHEDULERS[scheduler_name]
    except KeyError as error:
        raise ValueError(f"unknown scheduler: {scheduler_name}") from error
    storage_limit = network.get("storage_limit_bytes")
    if storage_limit is None:
        storage_limit = int(protocol["storage_capture_volumes"]) * capture_volume
    trace = scheduler(payloads, capacities, int(storage_limit))
    cohort_metrics = None
    if network.get("score_cohort") == "combined" and network.get("event"):
        events = {event["id"]: event for event in protocol["heldout"]["events"]}
        event = events[network["event"]]
        onset = int(event["start_contact"])
        duration = int(event["duration_contacts"])
        arrivals = set(range(onset - 3, onset + duration + 6))
        cohort = [payload for payload in payloads if payload.arrival_contact in arrivals]
        cohort_metrics = _metrics(cohort, evaluator, trace, capacities)
    output = _root(config, network["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    contacts = [
        {
            "contact": record.contact,
            "capacity_bytes": record.capacity_bytes,
            "sent_bytes": record.sent_bytes,
            "storage_bytes": record.storage_bytes,
            "base_pressure": record.base_pressure,
            "full_pressure": record.full_pressure,
            "service": [list(entry) for entry in record.service],
            "evictions": [list(entry) for entry in record.evictions],
        }
        for record in trace.contacts
    ]
    completions = [
        {
            "item_id": payload.item_id,
            "image_id": evaluator[payload.item_id].get("image_id"),
            "arrival_contact": payload.arrival_contact,
            "base_contact": trace.base_contact_by_item.get(payload.item_id),
            "full_contact": trace.full_contact_by_item.get(payload.item_id),
            "base_deadline": payload.arrival_contact + BASE_DEADLINE_CONTACTS,
            "full_deadline": payload.arrival_contact + FULL_DEADLINE_CONTACTS,
        }
        for payload in payloads
    ]
    result = {
        "scheduler": scheduler_name,
        "trace_sha256": trace_digest,
        "reference_trace_sha256": reference_digest,
        "reference_capture_volume_bytes": capture_volume,
        "items": len(payloads),
        "contacts": contacts,
        "completions": completions,
        "metrics": _metrics(payloads, evaluator, trace, capacities),
        "cohort_metrics": cohort_metrics,
    }
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
