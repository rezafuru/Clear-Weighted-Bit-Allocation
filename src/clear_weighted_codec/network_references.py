import csv
import json
import math
import statistics
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

from clear_weighted_codec.network_evaluation import _apportion, _metrics, _root
from clear_weighted_codec.network_heldout import _event_capacities
from clear_weighted_codec.network_inputs import (
    CODEC_SEEDS,
    _capture_volume,
    _load_inputs,
    _normalize_full_contacts,
    _payloads_from_rows,
    _sample,
    _stable_floor,
    _write_csv,
)
from clear_weighted_codec.scheduling import FULL_DEADLINE_CONTACTS, Payload, schedule_dpmw, schedule_reference

REFERENCE_POLICIES = (
    "full_chain_density_deadline_slack",
    "full_chain_value_density",
    "native_value",
    "dpmw",
    "edf_native_density",
)


def _finite_result_field(result: Any, name: str) -> float:
    try:
        value = float(getattr(result, name, math.nan))
    except (TypeError, ValueError):
        return math.nan
    return value if math.isfinite(value) else math.nan


def solve_offline_oracle(
    payloads: Sequence[Payload],
    clear_pixels: Mapping[int, float],
    capacities: Sequence[int],
    storage_limit_bytes: int,
    *,
    time_limit_seconds: float = 30.0,
    mip_rel_gap: float = 1.0e-6,
) -> dict[str, Any]:
    items = tuple(sorted(payloads, key=lambda item: (item.arrival_contact, item.item_id)))
    if not items or any(item.item_id not in clear_pixels for item in items):
        raise ValueError("oracle cohort is empty or lacks clear-pixel values")
    eligible_clear = math.fsum(float(clear_pixels[item.item_id]) for item in items)
    if eligible_clear <= 0.0:
        raise ValueError("oracle cohort must have positive clear-pixel mass")
    windows = tuple(
        tuple(range(item.arrival_contact, min(len(capacities) - 1, item.arrival_contact + FULL_DEADLINE_CONTACTS) + 1))
        for item in items
    )
    item_count = len(items)
    flow_index: dict[tuple[int, int], int] = {}
    next_variable = item_count
    for item_index, contacts in enumerate(windows):
        for contact in contacts:
            flow_index[item_index, contact] = next_variable
            next_variable += 1

    objective = np.zeros(next_variable, dtype=np.float64)
    objective[:item_count] = [-float(clear_pixels[item.item_id]) / eligible_clear for item in items]
    lower = np.zeros(next_variable, dtype=np.float64)
    upper = np.ones(next_variable, dtype=np.float64)
    integrality = np.zeros(next_variable, dtype=np.uint8)
    integrality[:item_count] = 1
    for item_index, item in enumerate(items):
        if item.full_bytes > storage_limit_bytes or item.full_bytes > sum(capacities[t] for t in windows[item_index]):
            upper[item_index] = 0.0
        for contact in windows[item_index]:
            upper[flow_index[item_index, contact]] = float(item.full_bytes)

    row_indices: list[int] = []
    column_indices: list[int] = []
    data: list[float] = []
    constraint_lower: list[float] = []
    constraint_upper: list[float] = []
    row = 0
    for item_index, item in enumerate(items):
        row_indices.append(row)
        column_indices.append(item_index)
        data.append(-float(item.full_bytes))
        for contact in windows[item_index]:
            row_indices.append(row)
            column_indices.append(flow_index[item_index, contact])
            data.append(1.0)
        constraint_lower.append(0.0)
        constraint_upper.append(0.0)
        row += 1
    for contact, capacity in enumerate(capacities):
        for item_index, contacts in enumerate(windows):
            if contact in contacts:
                row_indices.append(row)
                column_indices.append(flow_index[item_index, contact])
                data.append(1.0)
        constraint_lower.append(-np.inf)
        constraint_upper.append(float(capacity))
        row += 1
    for contact in range(len(capacities)):
        resident = False
        for item_index, item in enumerate(items):
            if not item.arrival_contact <= contact <= windows[item_index][-1]:
                continue
            resident = True
            row_indices.append(row)
            column_indices.append(item_index)
            data.append(float(item.full_bytes))
            for earlier in windows[item_index]:
                if earlier >= contact:
                    break
                row_indices.append(row)
                column_indices.append(flow_index[item_index, earlier])
                data.append(-1.0)
        if resident:
            constraint_lower.append(-np.inf)
            constraint_upper.append(float(storage_limit_bytes))
            row += 1

    matrix = csr_matrix((data, (row_indices, column_indices)), shape=(row, next_variable))
    started = time.perf_counter()
    result = milp(
        c=objective,
        integrality=integrality,
        bounds=Bounds(lower, upper),
        constraints=LinearConstraint(matrix, constraint_lower, constraint_upper),
        options={"presolve": True, "time_limit": time_limit_seconds, "mip_rel_gap": mip_rel_gap},
    )
    if result.x is None or int(result.status) != 0 or not bool(result.success):
        raise RuntimeError(f"offline oracle did not reach optimal status: {result.message}")
    solution = np.asarray(result.x, dtype=np.float64)
    selected = np.rint(solution[:item_count])
    if float(np.max(np.abs(solution[:item_count] - selected))) > 1.0e-5:
        raise RuntimeError("offline oracle returned fractional completion variables")

    completion_violation = 0.0
    for item_index, item in enumerate(items):
        sent = math.fsum(solution[flow_index[item_index, contact]] for contact in windows[item_index])
        completion_violation = max(completion_violation, abs(sent - item.full_bytes * selected[item_index]))
    capacity_violation = 0.0
    for contact, capacity in enumerate(capacities):
        sent = math.fsum(
            solution[flow_index[item_index, contact]]
            for item_index, contacts in enumerate(windows)
            if contact in contacts
        )
        capacity_violation = max(capacity_violation, sent - capacity)
    storage_violation = 0.0
    for contact in range(len(capacities)):
        stored = 0.0
        for item_index, item in enumerate(items):
            if not item.arrival_contact <= contact <= windows[item_index][-1]:
                continue
            stored += item.full_bytes * selected[item_index]
            stored -= math.fsum(
                solution[flow_index[item_index, earlier]] for earlier in windows[item_index] if earlier < contact
            )
        storage_violation = max(storage_violation, stored - storage_limit_bytes)
    if max(completion_violation, capacity_violation, storage_violation) > 1.0e-5:
        raise RuntimeError("offline oracle violates a model constraint")

    delivery = (
        math.fsum(
            float(clear_pixels[item.item_id]) for item_index, item in enumerate(items) if selected[item_index] == 1.0
        )
        / eligible_clear
    )
    dual_bound = _finite_result_field(result, "mip_dual_bound")
    if not math.isfinite(dual_bound):
        raise RuntimeError("offline oracle lacks a finite dual bound")
    raw_upper = -dual_bound
    if raw_upper + 1.0e-9 < delivery:
        raise RuntimeError("offline oracle dual bound is below the incumbent")
    certified_upper = min(1.0, max(delivery, raw_upper))
    return {
        "oracle_delivery_fraction": delivery,
        "certified_upper_delivery_fraction": certified_upper,
        "mip_gap": _finite_result_field(result, "mip_gap"),
        "status": int(result.status),
        "success": bool(result.success),
        "wall_seconds": time.perf_counter() - started,
        "max_completion_violation_bytes": completion_violation,
        "max_capacity_violation_bytes": max(0.0, capacity_violation),
        "max_storage_violation_bytes": max(0.0, storage_violation),
    }


def paired_two_way_cluster_bootstrap(
    tensor: np.ndarray, *, replicates: int = 100_000, seed: int = 20_260_801
) -> tuple[float, float, float]:
    if tensor.ndim != 4 or tensor.shape[:2] != (4, 5):
        raise ValueError("bootstrap tensor must be codec by backlog by event by capacity")
    generator = np.random.default_rng(seed)
    cell_means = tensor.mean(axis=(2, 3))
    codecs = generator.integers(0, tensor.shape[0], size=(replicates, tensor.shape[0]))
    backlogs = generator.integers(0, tensor.shape[1], size=(replicates, tensor.shape[1]))
    sampled = cell_means[codecs[:, :, None], backlogs[:, None, :]]
    estimates = sampled.mean(axis=(1, 2))
    lower, upper = np.quantile(estimates, (0.025, 0.975))
    return float(tensor.mean()), float(lower), float(upper)


def _bootstrap_rows(path: Path, replicates: int, seed: int) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["profile"] == "interrupted"]
    codecs = sorted({int(row["codec_seed"]) for row in rows})
    backlogs = sorted({int(row["backlog_seed"]) for row in rows})
    events = sorted({row["event_id"] for row in rows})
    fractions = sorted({float(row["capacity_fraction"]) for row in rows})
    expected_codecs = list(CODEC_SEEDS)
    expected_backlogs = [400, 401, 402, 403, 404]
    expected_events = ["s12_d1_uncompensated", "s18_d2_capped_recovery", "s6_d3_capped_recovery"]
    expected_fractions = [0.25, 0.35]
    if (
        codecs != expected_codecs
        or backlogs != expected_backlogs
        or events != expected_events
        or fractions != expected_fractions
    ):
        raise ValueError("heldout bootstrap grid differs from the paper")
    pairs = [
        (
            int(row["codec_seed"]),
            int(row["backlog_seed"]),
            row["event_id"],
            float(row["capacity_fraction"]),
            row["scheduler"],
        )
        for row in rows
    ]
    if len(pairs) != len(set(pairs)):
        raise ValueError("heldout bootstrap grid contains duplicate cells")
    index = {key: float(row["combined_deadline_full_fraction"]) for key, row in zip(pairs, rows, strict=True)}
    required = {
        (codec, backlog, event, fraction, scheduler)
        for codec in expected_codecs
        for backlog in expected_backlogs
        for event in expected_events
        for fraction in expected_fractions
        for scheduler in ("dpmw", "fixed_two_stage")
    }
    if not required.issubset(index) or sum(row["scheduler"] == "fixed_two_stage" for row in rows) != 120:
        raise ValueError("heldout bootstrap pairs are incomplete")
    output = []
    for comparator in ("fixed_two_stage",):
        tensor = np.empty((len(codecs), len(backlogs), len(events), len(fractions)), dtype=np.float64)
        for i, codec in enumerate(codecs):
            for j, backlog in enumerate(backlogs):
                for k, event in enumerate(events):
                    for m, fraction in enumerate(fractions):
                        key = (codec, backlog, event, fraction)
                        tensor[i, j, k, m] = index[(*key, "dpmw")] - index[(*key, comparator)]
        observed, lower, upper = paired_two_way_cluster_bootstrap(tensor, replicates=replicates, seed=seed)
        output.append(
            {
                "comparator": comparator,
                "observed_gain": observed,
                "ci95_lower": lower,
                "ci95_upper": upper,
                "replicates": replicates,
                "seed": seed,
                "codec_clusters": len(codecs),
                "backlog_clusters": len(backlogs),
            }
        )
    return output


def _quick_evidence(
    inputs: Mapping[int, Mapping[str, Sequence[Mapping[str, str]]]], detector: Mapping[str, float]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from scipy.stats import spearmanr

    progressive_seed_rows = []
    native_seed_rows = []
    for codec_seed in CODEC_SEEDS:
        rows = inputs[codec_seed]["cw_test"]
        base = [float(row["base_clear_psnr_db"]) for row in rows if math.isfinite(float(row["base_clear_psnr_db"]))]
        full = [float(row["full_clear_psnr_db"]) for row in rows if math.isfinite(float(row["full_clear_psnr_db"]))]
        progressive_seed_rows.append(
            {
                "base_clear_psnr_db": statistics.fmean(base),
                "full_clear_psnr_db": statistics.fmean(full),
                "wire_fraction": sum(int(row["base_bytes"]) for row in rows)
                / sum(int(row["full_bytes"]) for row in rows),
            }
        )
        predicted = np.asarray([float(row["native_value"]) for row in rows])
        clear = np.asarray([float(row["clear_pixels"]) for row in rows])
        native_seed_rows.append(
            {
                "spearman": float(spearmanr(predicted, clear).statistic),
                "mae_pixels": float(np.mean(np.abs(predicted - clear))),
            }
        )
    progressive = [
        {
            "split": "test",
            "images": len(CODEC_SEEDS) * len(inputs[CODEC_SEEDS[0]]["cw_test"]),
            "eligible_images": sum(
                math.isfinite(float(row["base_clear_psnr_db"]))
                for seed in CODEC_SEEDS
                for row in inputs[seed]["cw_test"]
            ),
            "base_clear_psnr_db": statistics.fmean(row["base_clear_psnr_db"] for row in progressive_seed_rows),
            "full_clear_psnr_db": statistics.fmean(row["full_clear_psnr_db"] for row in progressive_seed_rows),
            "base_to_full_loss_db": statistics.fmean(
                row["full_clear_psnr_db"] - row["base_clear_psnr_db"] for row in progressive_seed_rows
            ),
            "base_to_full_wire_fraction": statistics.fmean(row["wire_fraction"] for row in progressive_seed_rows),
            "codec_seeds": len(CODEC_SEEDS),
        }
    ]
    detector_rows = inputs[CODEC_SEEDS[0]]["cw_test"]
    detector_predicted = np.asarray([detector[row["image_id"]] for row in detector_rows])
    detector_clear = np.asarray([float(row["clear_pixels"]) for row in detector_rows])
    accuracy = [
        {
            "score": "native_readout",
            "images_per_seed": len(detector_rows),
            "codec_seeds": len(CODEC_SEEDS),
            "spearman": statistics.fmean(row["spearman"] for row in native_seed_rows),
            "mae_pixels": statistics.fmean(row["mae_pixels"] for row in native_seed_rows),
            "normalized_mae": statistics.fmean(row["mae_pixels"] for row in native_seed_rows) / 65536.0,
        },
        {
            "score": "standalone_detector",
            "images_per_seed": len(detector_rows),
            "codec_seeds": 1,
            "spearman": float(spearmanr(detector_predicted, detector_clear).statistic),
            "mae_pixels": float(np.mean(np.abs(detector_predicted - detector_clear))),
            "normalized_mae": float(np.mean(np.abs(detector_predicted - detector_clear))) / 65536.0,
        },
    ]
    return progressive, accuracy


def run_reference_grid(config: dict[str, Any]) -> dict[str, Any]:
    protocol = config["protocol"]
    heldout = protocol["heldout"]
    settings = protocol["references"]
    inputs, identity = _load_inputs(config)
    contacts = int(heldout["contacts"])
    arrivals = int(protocol["arrivals_per_contact"])
    target = float(protocol["target_mean_cloud_fraction"])
    headers = int(protocol["layer_header_bytes"])
    shape = ([int(value) for value in protocol["physical_contact_shape"]] * 2)[:contacts]
    policy_rows = []
    oracle_rows = []
    for codec_seed in CODEC_SEEDS:
        capture, _achieved = _capture_volume(inputs[codec_seed]["ca_valprop"], arrivals, target)
        storage = int(protocol["storage_capture_volumes"]) * capture
        for backlog_seed in heldout["backlog_seeds"]:
            sampled = _sample(inputs[codec_seed]["ca_test"], contacts, arrivals, int(backlog_seed), target)
            payloads, evaluator = _payloads_from_rows(
                inputs[codec_seed]["cw_test"], sampled, arrivals, "native", identity["detector"], headers
            )
            for fraction in heldout["capacity_fractions"]:
                nominal = _apportion(_stable_floor(float(fraction) * contacts * capture), shape)
                for event in heldout["events"]:
                    interrupted, matched = _event_capacities(nominal, event)
                    onset = int(event["start_contact"])
                    duration = int(event["duration_contacts"])
                    cohort = range(onset - 3, onset + duration + 6)
                    selected = [payload for payload in payloads if payload.arrival_contact in cohort]
                    for policy in (*REFERENCE_POLICIES, "local_two_deadline_pressure"):
                        scheduler = schedule_dpmw if policy == "dpmw" else None
                        trace = _normalize_full_contacts(
                            (
                                scheduler(payloads, interrupted, storage)
                                if scheduler
                                else schedule_reference(payloads, interrupted, storage, policy)
                            ),
                            payloads,
                        )
                        metrics = _metrics(selected, evaluator, trace, interrupted)
                        policy_rows.append(
                            {
                                "codec_seed": codec_seed,
                                "backlog_seed": backlog_seed,
                                "event_id": event["id"],
                                "capacity_fraction": fraction,
                                "policy": policy,
                                "deadline_usable_fraction": metrics["deadline_base_fraction"],
                                "deadline_full_fraction": metrics["deadline_full_fraction"],
                            }
                        )
                    clear = {payload.item_id: float(evaluator[payload.item_id]["clear_pixels"]) for payload in selected}
                    for role, capacities in (("interrupted", interrupted), ("matched_control", matched)):
                        dpmw_trace = _normalize_full_contacts(schedule_dpmw(payloads, capacities, storage), payloads)
                        dpmw = _metrics(selected, evaluator, dpmw_trace, capacities)["deadline_full_fraction"]
                        oracle_rows.append(
                            {
                                "codec_seed": codec_seed,
                                "backlog_seed": backlog_seed,
                                "event_id": event["id"],
                                "capacity_fraction": fraction,
                                "profile": role,
                                "dpmw_delivery_fraction": dpmw,
                                **solve_offline_oracle(
                                    selected,
                                    clear,
                                    capacities,
                                    storage,
                                    time_limit_seconds=float(settings["oracle_time_limit_seconds"]),
                                    mip_rel_gap=float(settings["oracle_mip_rel_gap"]),
                                ),
                            }
                        )

    if len(policy_rows) != 720 or len(oracle_rows) != 240:
        raise RuntimeError("reference grid is incomplete")
    reference_rows = []
    labels = {
        "full_chain_density_deadline_slack": "Density / deadline slack",
        "full_chain_value_density": "Value / residual full chain",
        "native_value": "Native value",
        "dpmw": "DPMW",
        "edf_native_density": "Earliest deadline first",
    }
    outage_oracle = [row for row in oracle_rows if row["profile"] == "interrupted"]
    reference_rows.append(
        {
            "policy_or_bound": "Offline upper bound",
            "deadline_usable_fraction": "",
            "deadline_full_fraction": statistics.fmean(
                row["certified_upper_delivery_fraction"] for row in outage_oracle
            ),
            "cells": len(outage_oracle),
        }
    )
    for policy in REFERENCE_POLICIES:
        selected_rows = [row for row in policy_rows if row["policy"] == policy]
        reference_rows.append(
            {
                "policy_or_bound": labels[policy],
                "deadline_usable_fraction": statistics.fmean(row["deadline_usable_fraction"] for row in selected_rows),
                "deadline_full_fraction": statistics.fmean(row["deadline_full_fraction"] for row in selected_rows),
                "cells": len(selected_rows),
            }
        )
    heldout_path = _root(config, config["network_grid"]["heldout_outputs"]["raw_trials"])
    with heldout_path.open(newline="", encoding="utf-8") as handle:
        fixed_rows = [
            row
            for row in csv.DictReader(handle)
            if row["profile"] == "interrupted" and row["scheduler"] == "fixed_two_stage"
        ]
    dpmw_mean = statistics.fmean(row["dpmw_delivery_fraction"] for row in outage_oracle)
    bound_mean = statistics.fmean(row["certified_upper_delivery_fraction"] for row in outage_oracle)
    fixed_mean = statistics.fmean(float(row["combined_deadline_full_fraction"]) for row in fixed_rows)
    oracle_summary = [
        {
            "cells": len(oracle_rows),
            "optimal_status_count": sum(row["status"] == 0 and row["success"] for row in oracle_rows),
            "max_mip_gap": max(row["mip_gap"] for row in oracle_rows),
            "outage_dpmw_to_bound_ratio": dpmw_mean / bound_mean,
            "fixed_to_bound_gap_closed_fraction": (dpmw_mean - fixed_mean) / (bound_mean - fixed_mean),
        }
    ]
    local_rows = [row for row in policy_rows if row["policy"] == "local_two_deadline_pressure"]
    dpmw_rows = [row for row in policy_rows if row["policy"] == "dpmw"]
    ablation = [
        {
            "component": "aggregate_deadline_pressure",
            "cells": len(local_rows),
            "dpmw_usable_fraction": statistics.fmean(row["deadline_usable_fraction"] for row in dpmw_rows),
            "local_usable_fraction": statistics.fmean(row["deadline_usable_fraction"] for row in local_rows),
            "dpmw_full_fraction": statistics.fmean(row["deadline_full_fraction"] for row in dpmw_rows),
            "local_full_fraction": statistics.fmean(row["deadline_full_fraction"] for row in local_rows),
        }
    ]
    outputs = config["network_grid"]["reference_outputs"]
    paths = {name: _root(config, value) for name, value in outputs.items()}
    _write_csv(paths["raw_policies"], policy_rows)
    _write_csv(paths["raw_oracle"], oracle_rows)
    _write_csv(paths["publication_references"], reference_rows)
    _write_csv(paths["publication_oracle"], oracle_summary)
    bootstrap = _bootstrap_rows(
        heldout_path,
        int(settings["bootstrap_replicates"]),
        int(settings["bootstrap_seed"]),
    )
    _write_csv(paths["publication_bootstrap"], bootstrap)
    progressive, accuracy = _quick_evidence(inputs, identity["detector"])
    _write_csv(paths["publication_progressive_quality"], progressive)
    _write_csv(paths["publication_readout_accuracy"], accuracy)
    _write_csv(paths["publication_ablation"], ablation)
    summary = {
        "policy_cells": len(policy_rows),
        "oracle_cells": len(oracle_rows),
        "references": reference_rows,
        "oracle": oracle_summary[0],
        "ablation": ablation[0],
        "bootstrap": bootstrap,
        "progressive_quality": progressive,
        "readout_accuracy": accuracy,
    }
    paths["summary"].parent.mkdir(parents=True, exist_ok=True)
    paths["summary"].write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
