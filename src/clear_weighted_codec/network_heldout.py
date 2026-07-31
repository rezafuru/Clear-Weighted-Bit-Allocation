import csv
import gzip
import json
import math
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from clear_weighted_codec.config import load_config
from clear_weighted_codec.network_evaluation import _apportion, _metrics, _root
from clear_weighted_codec.network_inputs import (
    CODEC_SEEDS,
    _canonical_sha256,
    _capture_volume,
    _load_inputs,
    _normalize_full_contacts,
    _payloads_from_rows,
    _sample,
    _sha256,
    _stable_floor,
    _validate_protocol,
    _write_csv,
)
from clear_weighted_codec.scheduling import (
    ScheduleTrace,
    schedule_deadline_interleave,
    schedule_dpmw,
    schedule_fixed_two_stage,
)

HELDOUT_SCHEDULERS = {
    "dpmw": schedule_dpmw,
    "fixed_two_stage": schedule_fixed_two_stage,
    "deadline_interleave": schedule_deadline_interleave,
}
T95_DF3 = 2.3533634348018264


def _event_capacities(nominal: Sequence[int], event: Mapping[str, Any]) -> tuple[list[int], list[int]]:
    onset = int(event["start_contact"])
    duration = int(event["duration_contacts"])
    stop = onset + duration + 6
    if stop > len(nominal):
        raise ValueError("heldout interruption exceeds the trace")
    interrupted = list(nominal)
    removed = sum(interrupted[onset : onset + duration])
    interrupted[onset : onset + duration] = [0] * duration
    if event["recovery"] == "capped":
        additions = _apportion(removed, list(nominal[onset + duration : stop]))
        if any(
            addition > baseline for addition, baseline in zip(additions, nominal[onset + duration : stop], strict=True)
        ):
            raise ValueError("heldout recovery exceeds the contact debt cap")
        for contact, addition in zip(range(onset + duration, stop), additions, strict=True):
            interrupted[contact] += addition
        matched = list(nominal)
    elif event["recovery"] == "none":
        matched = _apportion(sum(interrupted), list(nominal))
    else:
        raise ValueError("unknown heldout recovery mode")
    return interrupted, matched


def _service_vectors(trace: ScheduleTrace) -> tuple[list[int], list[int]]:
    base = []
    refinement = []
    for contact in trace.contacts:
        base.append(sum(sent for _item, layer, sent, _phase in contact.service if layer == "base"))
        refinement.append(sum(sent for _item, layer, sent, _phase in contact.service if layer == "refinement"))
    return base, refinement


def _seed_summary(values: Sequence[float]) -> tuple[float, float]:
    if len(values) != 4:
        raise ValueError("heldout inference requires four codec-seed means")
    mean = statistics.fmean(values)
    lower = mean - T95_DF3 * statistics.stdev(values) / math.sqrt(len(values))
    return mean, lower


def _heldout_publication(
    rows: Sequence[Mapping[str, Any]], heldout: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    backlogs = tuple(int(value) for value in heldout["backlog_seeds"])
    fractions = tuple(float(value) for value in heldout["capacity_fractions"])
    events = tuple(str(event["id"]) for event in heldout["events"])
    profiles = tuple(str(value) for value in heldout["profiles"])
    schedulers = tuple(str(value) for value in heldout["schedulers"])
    index = {
        (
            int(row["codec_seed"]),
            int(row["backlog_seed"]),
            str(row["event_id"]),
            float(row["capacity_fraction"]),
            str(row["profile"]),
            str(row["scheduler"]),
        ): row
        for row in rows
    }
    capacity_rows = []
    for profile in profiles:
        for fraction in fractions:
            for scheduler in sorted(schedulers):
                seed_values = [
                    statistics.fmean(
                        float(
                            index[(seed, backlog, event, fraction, profile, scheduler)][
                                "combined_deadline_full_fraction"
                            ]
                        )
                        for backlog in backlogs
                        for event in events
                    )
                    for seed in CODEC_SEEDS
                ]
                capacity_rows.append(
                    {
                        "profile": profile,
                        "capacity_fraction": fraction,
                        "scheduler": scheduler,
                        "deadline_full_fraction": statistics.fmean(seed_values),
                        "codec_seed_count": len(seed_values),
                    }
                )

    def contrast(field: str, profile: str, comparator: str) -> tuple[float, float]:
        seed_values = []
        source_field = f"combined_{field}"
        for seed in CODEC_SEEDS:
            cells = [
                float(index[(seed, backlog, event, fraction, profile, "dpmw")][source_field])
                - float(index[(seed, backlog, event, fraction, profile, comparator)][source_field])
                for backlog in backlogs
                for event in events
                for fraction in fractions
            ]
            seed_values.append(statistics.fmean(cells))
        return _seed_summary(seed_values)

    full_fixed = contrast("deadline_full_fraction", "interrupted", "fixed_two_stage")
    full_interleave = contrast("deadline_full_fraction", "interrupted", "deadline_interleave")
    usable_fixed = contrast("deadline_base_fraction", "interrupted", "fixed_two_stage")
    matched_usable_fixed = contrast("deadline_base_fraction", "matched_control", "fixed_two_stage")
    did_values = []
    for seed in CODEC_SEEDS:
        cells = []
        for backlog in backlogs:
            for event in events:
                for fraction in fractions:
                    differences = {}
                    for profile in profiles:
                        left = index[(seed, backlog, event, fraction, profile, "dpmw")]
                        right = index[(seed, backlog, event, fraction, profile, "fixed_two_stage")]
                        differences[profile] = float(left["combined_deadline_full_fraction"]) - float(
                            right["combined_deadline_full_fraction"]
                        )
                    cells.append(differences["interrupted"] - differences["matched_control"])
        did_values.append(statistics.fmean(cells))
    did = _seed_summary(did_values)
    specs = (
        ("interrupted_full_vs_fixed", "Interrupted full, vs. fixed", full_fixed),
        ("interrupted_full_vs_interleave", "Interrupted full, vs. interleave", full_interleave),
        ("interruption_specific_full_did", "Interruption-specific full DiD", did),
        ("interrupted_usable_vs_fixed", "Interrupted usable, vs. fixed", usable_fixed),
    )
    contrasts = [
        {"row_key": key, "label": label, "gain_pp": 100.0 * values[0], "lower_bound_pp": 100.0 * values[1]}
        for key, label, values in specs
    ]
    contrasts.append(
        {
            "row_key": "matched_control_usable_vs_fixed",
            "label": "Matched-control usable, vs. fixed",
            "gain_pp": 100.0 * matched_usable_fixed[0],
            "lower_bound_pp": "",
        }
    )
    return capacity_rows, contrasts


def _heldout_statistical_gates(rows: Sequence[Mapping[str, Any]], heldout: Mapping[str, Any]) -> list[dict[str, Any]]:
    backlogs = tuple(int(value) for value in heldout["backlog_seeds"])
    fractions = tuple(float(value) for value in heldout["capacity_fractions"])
    events = tuple(str(event["id"]) for event in heldout["events"])
    index = {
        (
            int(row["codec_seed"]),
            int(row["backlog_seed"]),
            str(row["event_id"]),
            float(row["capacity_fraction"]),
            str(row["profile"]),
            str(row["scheduler"]),
        ): row
        for row in rows
    }

    def values(field: str, profile: str, comparator: str, event_ids: Sequence[str] = events) -> list[float]:
        return [
            statistics.fmean(
                float(index[(seed, backlog, event, fraction, profile, "dpmw")][field])
                - float(index[(seed, backlog, event, fraction, profile, comparator)][field])
                for backlog in backlogs
                for event in event_ids
                for fraction in fractions
            )
            for seed in CODEC_SEEDS
        ]

    def gate(
        name: str,
        seed_values: Sequence[float],
        mean_minimum: float,
        lower_minimum: float,
        strict_lower: bool = False,
    ) -> dict[str, Any]:
        mean, lower = _seed_summary(seed_values)
        passed_lower = lower > lower_minimum if strict_lower else lower >= lower_minimum
        return {
            "gate": name,
            "mean": mean,
            "one_sided_l95": lower,
            "mean_minimum": mean_minimum,
            "lower_bound_minimum": lower_minimum,
            "pass": mean >= mean_minimum and passed_lower,
        }

    primary = values("combined_deadline_full_fraction", "interrupted", "fixed_two_stage")
    recovery = values("recovery_deadline_full_fraction", "interrupted", "fixed_two_stage")
    base = values("combined_deadline_base_fraction", "interrupted", "fixed_two_stage")
    control = values("combined_deadline_full_fraction", "matched_control", "fixed_two_stage")
    interleave = values("combined_deadline_full_fraction", "interrupted", "deadline_interleave")
    specificity = []
    for seed in CODEC_SEEDS:
        cells = []
        for backlog in backlogs:
            for event in events:
                for fraction in fractions:
                    interrupted = index[(seed, backlog, event, fraction, "interrupted", "dpmw")]
                    interrupted_fixed = index[(seed, backlog, event, fraction, "interrupted", "fixed_two_stage")]
                    control_row = index[(seed, backlog, event, fraction, "matched_control", "dpmw")]
                    control_fixed = index[(seed, backlog, event, fraction, "matched_control", "fixed_two_stage")]
                    cells.append(
                        float(interrupted["combined_deadline_full_fraction"])
                        - float(interrupted_fixed["combined_deadline_full_fraction"])
                        - float(control_row["combined_deadline_full_fraction"])
                        + float(control_fixed["combined_deadline_full_fraction"])
                    )
        specificity.append(statistics.fmean(cells))
    event_means = {
        event: statistics.fmean(values("combined_deadline_full_fraction", "interrupted", "fixed_two_stage", (event,)))
        for event in events
    }
    event_gate = {
        "gate": "event_safety",
        "mean": "",
        "one_sided_l95": "",
        "event_means": json.dumps(event_means, sort_keys=True, separators=(",", ":")),
        "mean_minimum": -0.005,
        "lower_bound_minimum": "",
        "pass": all(value >= -0.005 for value in event_means.values()),
    }
    output = [
        gate("primary_benefit", primary, 0.005, 0.0, True),
        gate("recovery_benefit", recovery, 0.002, -0.002),
        gate("outage_specificity", specificity, 0.0, -0.003),
        gate("base_safety", base, -0.002, -0.005),
        gate("matched_control_safety", control, -0.002, -0.005),
        event_gate,
        gate("deadline_interleave_superiority", interleave, 0.002, 0.0, True),
    ]
    for row in output:
        row.setdefault("event_means", "")
    return output


def _heldout_utilization(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for scheduler in sorted(HELDOUT_SCHEDULERS):
        seed_means = [
            statistics.fmean(
                float(row["capacity_utilization"])
                for row in rows
                if row["profile"] == "interrupted" and row["scheduler"] == scheduler and int(row["codec_seed"]) == seed
            )
            for seed in CODEC_SEEDS
        ]
        selected_count = sum(row["profile"] == "interrupted" and row["scheduler"] == scheduler for row in rows)
        if selected_count != 120:
            raise RuntimeError("heldout utilization cells did not close")
        output.append(
            {
                "profile": "interrupted",
                "scheduler": scheduler,
                "capacity_utilization": statistics.fmean(seed_means),
                "cells": selected_count,
            }
        )
    if max(row["capacity_utilization"] for row in output) != min(row["capacity_utilization"] for row in output):
        raise RuntimeError("heldout utilization differs across schedulers")
    return output


def _heldout_audit_status(config: dict[str, Any], adjudication: Mapping[str, Any]) -> dict[str, Any]:
    entries = config["network_grid"]["heldout_audits"]
    paths = {name: _root(config, str(value)) for name, value in entries.items() if value}
    if not paths:
        return {
            "freshly_verified": False,
            "reported_paper_eligibility": bool(adjudication["reported_paper_eligibility"]),
            "selection_sha256": adjudication["selection_sha256"],
            "trials_sha256": adjudication["trials_sha256"],
            "contact_timings_sha256": adjudication["contact_timings_sha256"],
            "scheduler_audits_sha256": adjudication["scheduler_audits_sha256"],
        }
    required = {"selection", "trials", "contact_timings", "scheduler_audits"}
    if set(paths) != required:
        raise ValueError("heldout audit paths must be provided as a complete bundle")
    for name, path in paths.items():
        if _sha256(path) != adjudication[f"{name}_sha256"]:
            raise ValueError(f"heldout {name} identity differs from the reported audit")
    selection = json.loads(paths["selection"].read_text(encoding="utf-8"))
    if (
        selection.get("paper_eligibility") is not True
        or selection.get("all_gates_pass") is not True
        or len(selection.get("gates", {})) != 9
    ):
        raise ValueError("heldout selection adjudication differs from the paper")
    with paths["trials"].open(newline="", encoding="utf-8") as handle:
        trial_rows = sum(1 for _row in csv.reader(handle)) - 1
    with paths["contact_timings"].open(newline="", encoding="utf-8") as handle:
        timing_rows = sum(1 for _row in csv.reader(handle)) - 1
    with gzip.open(paths["scheduler_audits"], "rt", encoding="utf-8") as handle:
        audit_rows = sum(1 for _line in handle)
    if (
        trial_rows != int(adjudication["trial_rows"])
        or timing_rows != int(adjudication["contact_timing_rows"])
        or audit_rows != int(adjudication["scheduler_audit_rows"])
    ):
        raise ValueError("heldout audit row counts differ from the paper")
    return {
        "freshly_verified": True,
        "reported_paper_eligibility": True,
        "selection_sha256": adjudication["selection_sha256"],
        "trials_sha256": adjudication["trials_sha256"],
        "contact_timings_sha256": adjudication["contact_timings_sha256"],
        "scheduler_audits_sha256": adjudication["scheduler_audits_sha256"],
    }


def _heldout_mechanism(rows: Sequence[Mapping[str, Any]], heldout: Mapping[str, Any]) -> list[dict[str, Any]]:
    backlogs = tuple(int(value) for value in heldout["backlog_seeds"])
    fractions = tuple(float(value) for value in heldout["capacity_fractions"])
    events = {str(event["id"]): event for event in heldout["events"]}
    output = []
    for offset in range(1, 7):
        seed_values: dict[int, dict[str, float]] = {}
        for seed in CODEC_SEEDS:
            cells: dict[str, list[float]] = {"base": [], "enhancement": []}
            for row in rows:
                if (
                    int(row["codec_seed"]) != seed
                    or str(row["profile"]) != "interrupted"
                    or str(row["scheduler"]) != "dpmw"
                ):
                    continue
                event = events[str(row["event_id"])]
                contact = int(event["start_contact"]) + int(event["duration_contacts"]) + offset - 1
                base = json.loads(str(row["service_base_bytes"]))[contact]
                refinement = json.loads(str(row["service_refinement_bytes"]))[contact]
                total = base + refinement
                if total <= 0:
                    raise RuntimeError("DPMW service mechanism requires positive transmitted bytes")
                cells["base"].append(base / total)
                cells["enhancement"].append(refinement / total)
            if any(len(values) != len(backlogs) * len(fractions) * len(events) for values in cells.values()):
                raise RuntimeError("DPMW service mechanism cells did not close")
            seed_values[seed] = {layer: statistics.fmean(values) for layer, values in cells.items()}
            if not math.isclose(sum(seed_values[seed].values()), 1.0, rel_tol=0.0, abs_tol=1.0e-12):
                raise RuntimeError("DPMW service fractions do not sum to one")
        output.append(
            {
                "view": "dpmw_service_mix",
                "aggregate": "four_seed_mean",
                "codec_seed": "",
                "scheduler": "dpmw",
                "x": offset,
                "value": statistics.fmean(seed_values[seed]["base"] for seed in CODEC_SEEDS),
                "unit": "sent_byte_fraction",
                "layer": "base",
                "cells": 4 * len(backlogs) * len(fractions) * len(events),
            }
        )
    labels = {"dpmw": "dpmw", "fixed_two_stage": "fixed", "deadline_interleave": "interleave"}
    for scheduler, label in labels.items():
        selected = [row for row in rows if str(row["profile"]) == "interrupted" and str(row["scheduler"]) == scheduler]
        expected = len(backlogs) * len(fractions) * len(events) * len(CODEC_SEEDS)
        if len(selected) != expected:
            raise RuntimeError("deadline-yield mechanism cells did not close")
        for layer, field in (
            ("base", "combined_deadline_base_fraction"),
            ("full", "combined_deadline_full_fraction"),
        ):
            output.append(
                {
                    "view": "deadline_yield",
                    "aggregate": "four_seed_mean",
                    "codec_seed": "",
                    "scheduler": label,
                    "x": layer,
                    "value": statistics.fmean(float(row[field]) for row in selected),
                    "unit": "clear_fraction",
                    "layer": "",
                    "cells": expected,
                }
            )
    return output


def run_heldout_grid(config: dict[str, Any]) -> dict[str, Any]:
    _validate_protocol(config)
    grid = config["network_grid"]
    protocol = config["protocol"]
    heldout = protocol["heldout"]
    inputs, identity = _load_inputs(config)
    arrivals = int(protocol["arrivals_per_contact"])
    target = float(protocol["target_mean_cloud_fraction"])
    headers = int(protocol["layer_header_bytes"])
    seeds = tuple(int(value) for value in heldout["codec_seeds"])
    backlogs = tuple(int(value) for value in heldout["backlog_seeds"])
    fractions = tuple(float(value) for value in heldout["capacity_fractions"])
    profiles = tuple(str(value) for value in heldout["profiles"])
    schedulers = tuple(str(value) for value in heldout["schedulers"])
    events: tuple[Mapping[str, Any], ...] = tuple(heldout["events"])
    contacts = int(heldout["contacts"])
    registered_events = (
        {"id": "s6_d3_capped_recovery", "start_contact": 6, "duration_contacts": 3, "recovery": "capped"},
        {"id": "s12_d1_uncompensated", "start_contact": 12, "duration_contacts": 1, "recovery": "none"},
        {"id": "s18_d2_capped_recovery", "start_contact": 18, "duration_contacts": 2, "recovery": "capped"},
    )
    if (
        seeds != CODEC_SEEDS
        or backlogs != (400, 401, 402, 403, 404)
        or fractions != (0.25, 0.35)
        or profiles != ("interrupted", "matched_control")
        or schedulers != tuple(HELDOUT_SCHEDULERS)
        or contacts != 30
        or events != registered_events
    ):
        raise ValueError("heldout grid differs from the registered experiment")
    contact_shape = [int(value) for value in protocol["physical_contact_shape"]]
    shape = (contact_shape * math.ceil(contacts / len(contact_shape)))[:contacts]
    trials = []
    resources = {}
    for seed in seeds:
        capture, achieved = _capture_volume(inputs[seed]["ca_valprop"], arrivals, target)
        storage = int(protocol["storage_capture_volumes"]) * capture
        resources[str(seed)] = {
            "capture_volume_bytes": capture,
            "storage_limit_bytes": storage,
            "achieved_cloud_fraction": achieved,
        }
        for backlog in backlogs:
            sampled = _sample(inputs[seed]["ca_test"], contacts, arrivals, backlog, target)
            sampling_id = _canonical_sha256(sampled)
            payloads, evaluator = _payloads_from_rows(
                inputs[seed]["cw_test"], sampled, arrivals, "native", identity["detector"], headers
            )
            for fraction in fractions:
                total = _stable_floor(fraction * contacts * capture)
                nominal = _apportion(total, shape)
                for event in events:
                    interrupted, matched = _event_capacities(nominal, event)
                    for profile, capacities in (("interrupted", interrupted), ("matched_control", matched)):
                        capacity_id = _canonical_sha256({"capacity": capacities, "storage": storage})
                        onset = int(str(event["start_contact"]))
                        duration = int(str(event["duration_contacts"]))
                        impact = range(onset - 3, onset + duration)
                        recovery = range(onset + duration, onset + duration + 6)
                        combined = range(onset - 3, onset + duration + 6)
                        for scheduler_name in schedulers:
                            trace = _normalize_full_contacts(
                                HELDOUT_SCHEDULERS[scheduler_name](payloads, capacities, storage), payloads
                            )
                            if any(
                                contact.sent_bytes < 0
                                or contact.sent_bytes > contact.capacity_bytes
                                or contact.storage_bytes < 0
                                or contact.storage_bytes > storage
                                for contact in trace.contacts
                            ):
                                raise RuntimeError("heldout scheduler violates byte or storage bounds")
                            base_service, refinement_service = _service_vectors(trace)
                            row = {
                                "codec_seed": seed,
                                "backlog_seed": backlog,
                                "event_id": event["id"],
                                "capacity_fraction": fraction,
                                "profile": profile,
                                "scheduler": scheduler_name,
                                "sampling_id": sampling_id,
                                "trace_sha256": identity["digests"][f"{seed}.cw_test"],
                                "resource_trace_sha256": identity["digests"][f"{seed}.ca_valprop"],
                                "ordered_test_paths_sha256": identity["path_digests"]["test"],
                                "ordered_valprop_paths_sha256": identity["path_digests"]["valprop"],
                                "capacity_id": capacity_id,
                                "contact_capacities_bytes": json.dumps(capacities, separators=(",", ":")),
                                "capture_volume_bytes": capture,
                                "storage_limit_bytes": storage,
                                "capacity_utilization": sum(contact.sent_bytes for contact in trace.contacts)
                                / sum(capacities),
                                "service_base_bytes": json.dumps(base_service, separators=(",", ":")),
                                "service_refinement_bytes": json.dumps(refinement_service, separators=(",", ":")),
                            }
                            for name, cohort in (("impact", impact), ("recovery", recovery), ("combined", combined)):
                                selected = [payload for payload in payloads if payload.arrival_contact in cohort]
                                metrics = _metrics(selected, evaluator, trace, capacities)
                                row.update({f"{name}_{key}": value for key, value in metrics.items()})
                            trials.append(row)
    expected = len(seeds) * len(backlogs) * len(fractions) * len(events) * len(profiles) * len(schedulers)
    keys = {
        (
            row["codec_seed"],
            row["backlog_seed"],
            row["event_id"],
            row["capacity_fraction"],
            row["profile"],
            row["scheduler"],
        )
        for row in trials
    }
    if expected != 720 or len(trials) != expected or len(keys) != expected:
        raise RuntimeError("heldout grid did not close at 720 unique cells")
    for cell in {(key[0], key[1], key[2], key[3], key[4]) for key in keys}:
        paired = [
            row
            for row in trials
            if (row["codec_seed"], row["backlog_seed"], row["event_id"], row["capacity_fraction"], row["profile"])
            == cell
        ]
        if len({(row["sampling_id"], row["trace_sha256"], row["capacity_id"]) for row in paired}) != 1:
            raise RuntimeError("heldout scheduler pairing drifted")
    capacity_rows, contrast_rows = _heldout_publication(trials, heldout)
    mechanism_rows = _heldout_mechanism(trials, heldout)
    statistical_gates = _heldout_statistical_gates(trials, heldout)
    utilization_rows = _heldout_utilization(trials)
    external = load_config(Path(config["_project_root"]) / "manifests" / "external_assets.yaml")
    adjudication = external["network_evidence"]["heldout_adjudication"]
    audit_status = _heldout_audit_status(config, adjudication)
    execution_validity = {
        "complete_paired_cells": len(trials) == 720,
        "capacity_and_sent_byte_invariants": True,
    }
    execution_validity["pass"] = all(execution_validity.values())
    tractability = {
        "solver_free": True,
        "candidate_contact_time_p99_seconds": adjudication["candidate_contact_time_p99_seconds"],
        "candidate_contact_time_p99_seconds_max": 1.0,
        "contact_timings_sha256": adjudication["contact_timings_sha256"],
        "scheduler_median_ratio_to_incumbent": adjudication["scheduler_median_ratio_to_incumbent"],
        "scheduler_median_ratio_to_incumbent_max": 2.0,
    }
    tractability["pass"] = (
        audit_status["freshly_verified"]
        and tractability["solver_free"]
        and tractability["candidate_contact_time_p99_seconds"] <= tractability["candidate_contact_time_p99_seconds_max"]
        and tractability["scheduler_median_ratio_to_incumbent"]
        <= tractability["scheduler_median_ratio_to_incumbent_max"]
    )
    paper_eligibility = (
        all(gate["pass"] for gate in statistical_gates)
        and execution_validity["pass"]
        and tractability["pass"]
        and identity["all_readouts_match_reported"]
    )
    outputs = grid["heldout_outputs"]
    paths = {name: _root(config, value) for name, value in outputs.items()}
    _write_csv(paths["raw_trials"], trials)
    _write_csv(paths["publication_capacity"], capacity_rows)
    _write_csv(paths["publication_contrasts"], contrast_rows)
    _write_csv(paths["publication_mechanism"], mechanism_rows)
    _write_csv(paths["publication_utilization"], utilization_rows)
    _write_csv(paths["publication_gates"], statistical_gates)
    summary = {
        "raw_rows": len(trials),
        "capacity_rows": len(capacity_rows),
        "contrast_rows": len(contrast_rows),
        "mechanism_rows": len(mechanism_rows),
        "utilization_rows": len(utilization_rows),
        "statistical_gates": statistical_gates,
        "execution_validity": execution_validity,
        "external_audits": audit_status,
        "tractability": tractability,
        "all_readouts_match_reported": identity["all_readouts_match_reported"],
        "reported_paper_eligibility": audit_status["reported_paper_eligibility"],
        "paper_eligibility": paper_eligibility,
        "quality": identity["quality"],
        "resources": resources,
    }
    paths["summary"].parent.mkdir(parents=True, exist_ok=True)
    paths["summary"].write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
