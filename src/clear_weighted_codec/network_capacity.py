import json
import math
import statistics
from collections.abc import Callable, Mapping, Sequence
from itertools import pairwise
from typing import Any

import clear_weighted_codec.scheduling as scheduling
from clear_weighted_codec.network_evaluation import _apportion, _metrics, _root
from clear_weighted_codec.network_inputs import (
    CODEC_SEEDS,
    _canonical_sha256,
    _capture_volume,
    _load_inputs,
    _normalize_full_contacts,
    _payloads_from_rows,
    _quality_rows,
    _sample,
    _stable_floor,
    _validate_protocol,
    _write_csv,
)
from clear_weighted_codec.scheduling import (
    Payload,
    ScheduleTrace,
    schedule_deadline_interleave,
    schedule_fixed_two_stage,
)

CAPACITY_ARMS = (
    "atomic_common_detector",
    "two_stage_uniform_value",
    "two_stage_native_readout",
    "two_stage_common_detector",
    "progressive_fifo",
    "deadline_interleave_native_readout",
)
CAPACITY_SERIES = (
    (0, "ca_native", "CA native", "ca", "two_stage_native_readout"),
    (1, "cw_native", "CW native", "cw", "two_stage_native_readout"),
    (2, "ca_common", "CA common", "ca", "two_stage_common_detector"),
    (3, "cw_common", "CW common", "cw", "two_stage_common_detector"),
    (4, "cw_uniform", "CW uniform", "cw", "two_stage_uniform_value"),
)
T95_DF3 = 2.3533634348018264
CURVE_METRICS = (
    ("deadline_base_fraction", "deadline_usable_clear_fraction"),
    ("deadline_full_fraction", "deadline_full_clear_fraction"),
)
AUC_CONTRASTS = (
    (
        "cw_native_minus_ca_native",
        ("cw", "two_stage_native_readout"),
        ("ca", "two_stage_native_readout"),
    ),
    (
        "cw_common_detector_minus_ca_common_detector",
        ("cw", "two_stage_common_detector"),
        ("ca", "two_stage_common_detector"),
    ),
    (
        "within_cw_native_minus_uniform",
        ("cw", "two_stage_native_readout"),
        ("cw", "two_stage_uniform_value"),
    ),
)


def _capacity_arm(
    arm: str,
    rows: Sequence[dict[str, str]],
    sampled: Sequence[int],
    arrivals: int,
    detector: Mapping[str, float],
    header_bytes: int,
) -> tuple[list[Payload], dict[int, dict[str, str]], Callable[[Sequence[Payload], Sequence[int], int], ScheduleTrace]]:
    signal = "native"
    scheduler: Callable[[Sequence[Payload], Sequence[int], int], ScheduleTrace] = schedule_fixed_two_stage
    if arm == "atomic_common_detector":
        signal = "common"
        scheduler = _required_scheduler("schedule_ranked_atomic")
    elif arm == "two_stage_uniform_value":
        signal = "uniform"
        scheduler = _required_scheduler("schedule_fixed_two_stage_uniform")
    elif arm == "two_stage_common_detector":
        signal = "common"
    elif arm == "progressive_fifo":
        signal = "uniform"
        scheduler = _required_scheduler("schedule_progressive_fifo")
    elif arm == "deadline_interleave_native_readout":
        scheduler = schedule_deadline_interleave
    elif arm != "two_stage_native_readout":
        raise ValueError(f"unknown capacity arm: {arm}")
    payloads, evaluator = _payloads_from_rows(rows, sampled, arrivals, signal, detector, header_bytes)
    if arm == "atomic_common_detector":
        payloads = [
            Payload(
                item_id=payload.item_id,
                arrival_contact=payload.arrival_contact,
                base_bytes=payload.full_bytes - header_bytes,
                refinement_bytes=0,
                native_value=payload.native_value,
            )
            for payload in payloads
        ]
    return payloads, evaluator, scheduler


def _required_scheduler(name: str) -> Callable[[Sequence[Payload], Sequence[int], int], ScheduleTrace]:
    scheduler = getattr(scheduling, name, None)
    if not callable(scheduler):
        raise RuntimeError(f"capacity grid requires clear_weighted_codec.scheduling.{name}")
    return scheduler


def _validate_capacity_schedulers() -> None:
    for name in ("schedule_ranked_atomic", "schedule_fixed_two_stage_uniform", "schedule_progressive_fifo"):
        _required_scheduler(name)


def _capacity_aggregate(rows: Sequence[Mapping[str, Any]], fractions: Sequence[float]) -> list[dict[str, Any]]:
    index = {
        (
            int(row["codec_seed"]),
            int(row["backlog_seed"]),
            str(row["profile"]),
            float(row["capacity_fraction"]),
            str(row["objective"]),
            str(row["arm"]),
        ): float(row["deadline_full_fraction"])
        for row in rows
    }
    output = []
    for order, key, label, objective, arm in CAPACITY_SERIES:
        for fraction in fractions:
            seed_means = [
                statistics.fmean(index[(seed, backlog, "physical", fraction, objective, arm)] for backlog in range(5))
                for seed in CODEC_SEEDS
            ]
            output.append(
                {
                    "series_order": order,
                    "series_key": key,
                    "series_label": label,
                    "objective": objective,
                    "arm": arm,
                    "capacity_fraction": fraction,
                    "mean_clear_fraction": statistics.fmean(seed_means),
                    "min_clear_fraction": min(seed_means),
                    "max_clear_fraction": max(seed_means),
                    "codec_seed_count": len(CODEC_SEEDS),
                    "observation_count": len(seed_means),
                }
            )
    return output


def _trapezoidal_auc(points: Sequence[tuple[float, float]], width: float) -> float:
    ordered = sorted(points)
    if len(ordered) < 2 or len({point[0] for point in ordered}) != len(ordered):
        raise ValueError("capacity AUC requires a complete unique grid")
    return (
        sum((right_x - left_x) * (left_y + right_y) / 2.0 for (left_x, left_y), (right_x, right_y) in pairwise(ordered))
        / width
    )


def _first_threshold(points: Sequence[tuple[float, float]], threshold: float) -> float | None:
    ordered = sorted(points)
    if ordered[0][1] >= threshold:
        return ordered[0][0]
    for (left_x, left_y), (right_x, right_y) in pairwise(ordered):
        if left_y < threshold <= right_y:
            if right_y == left_y:
                return right_x
            return left_x + (threshold - left_y) * (right_x - left_x) / (right_y - left_y)
    return None


def _capacity_curves(
    rows: Sequence[Mapping[str, Any]], fractions: Sequence[float]
) -> dict[tuple[int, str, str, str, str], list[tuple[float, float]]]:
    cells: dict[tuple[int, str, str, str, str, float], list[float]] = {}
    for row in rows:
        for source_metric, paper_metric in CURVE_METRICS:
            key = (
                int(row["codec_seed"]),
                str(row["profile"]),
                str(row["objective"]),
                str(row["arm"]),
                paper_metric,
                float(row["capacity_fraction"]),
            )
            cells.setdefault(key, []).append(float(row[source_metric]))
    curves: dict[tuple[int, str, str, str, str], list[tuple[float, float]]] = {}
    for key, values in cells.items():
        curve_key = key[:5]
        curves.setdefault(curve_key, []).append((key[5], statistics.fmean(values)))
    expected_fractions = tuple(float(value) for value in fractions)
    if any(tuple(point[0] for point in sorted(points)) != expected_fractions for points in curves.values()):
        raise ValueError("capacity curve does not cover the registered fraction grid")
    return curves


def _capacity_analysis(
    rows: Sequence[Mapping[str, Any]], fractions: Sequence[float]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    curves = _capacity_curves(rows, fractions)
    width = float(fractions[-1]) - float(fractions[0])
    auc = {key: _trapezoidal_auc(points, width) for key, points in curves.items()}
    profiles = sorted({key[1] for key in curves})
    inference = []
    for profile in profiles:
        for _source_metric, paper_metric in CURVE_METRICS:
            for contrast, left, right in AUC_CONTRASTS:
                values = {
                    seed: auc[(seed, profile, *left, paper_metric)] - auc[(seed, profile, *right, paper_metric)]
                    for seed in CODEC_SEEDS
                }
                mean = statistics.fmean(values.values())
                deviation = statistics.stdev(values.values())
                lower = mean - T95_DF3 * deviation / math.sqrt(len(values))
                positive_l95 = lower > 0.0
                mean_gain = mean >= 0.01
                inference.append(
                    {
                        "profile": profile,
                        "metric": paper_metric,
                        "contrast": contrast,
                        "mean_normalized_auc_delta": mean,
                        "standard_deviation": deviation,
                        "one_sided_l95": lower,
                        "positive_l95": positive_l95,
                        "mean_gain_at_least_one_percentage_point": mean_gain,
                        "cell_satisfies_success_condition": positive_l95 and mean_gain,
                        "per_seed": json.dumps(values, sort_keys=True, separators=(",", ":")),
                        "codec_seed_count": len(values),
                    }
                )
    thresholds = []
    for key, points in sorted(curves.items()):
        seed, profile, objective, arm, metric = key
        for threshold in (0.90, 0.95, 0.99):
            crossing = _first_threshold(points, threshold)
            thresholds.append(
                {
                    "aggregate": "codec_seed",
                    "codec_seed": seed,
                    "profile": profile,
                    "objective": objective,
                    "arm": arm,
                    "metric": metric,
                    "threshold": threshold,
                    "status": "reached" if crossing is not None else "unreached",
                    "first_capacity_fraction": crossing,
                }
            )
    descriptive: dict[tuple[str, str, str, str], list[list[tuple[float, float]]]] = {}
    for key, points in curves.items():
        _seed, profile, objective, arm, metric = key
        descriptive.setdefault((profile, objective, arm, metric), []).append(points)
    for descriptive_key, seed_curves in sorted(descriptive.items()):
        profile, objective, arm, metric = descriptive_key
        points = [
            (fraction, statistics.fmean(dict(curve)[fraction] for curve in seed_curves)) for fraction in fractions
        ]
        for threshold in (0.90, 0.95, 0.99):
            crossing = _first_threshold(points, threshold)
            thresholds.append(
                {
                    "aggregate": "four_seed_mean",
                    "codec_seed": "",
                    "profile": profile,
                    "objective": objective,
                    "arm": arm,
                    "metric": metric,
                    "threshold": threshold,
                    "status": "reached" if crossing is not None else "unreached",
                    "first_capacity_fraction": crossing,
                }
            )
    controls = []
    for objective in ("cw", "ca"):
        for comparator, arm in (
            ("deadline_interleave", "deadline_interleave_native_readout"),
            ("progressive_fifo", "progressive_fifo"),
        ):
            gains = {}
            for _source_metric, paper_metric in CURVE_METRICS:
                auc_values = [
                    auc[(seed, "physical", objective, "two_stage_native_readout", paper_metric)]
                    - auc[(seed, "physical", objective, arm, paper_metric)]
                    for seed in CODEC_SEEDS
                ]
                gains[paper_metric] = 100.0 * statistics.fmean(auc_values)
            controls.append(
                {
                    "objective": objective,
                    "comparator": comparator,
                    "deadline_usable_gain_pp": gains["deadline_usable_clear_fraction"],
                    "deadline_full_gain_pp": gains["deadline_full_clear_fraction"],
                }
            )
    return inference, thresholds, controls


def _capacity_decisions(inference: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
    index = {
        (str(row["profile"]), str(row["metric"]), str(row["contrast"])): bool(row["cell_satisfies_success_condition"])
        for row in inference
    }
    profiles = sorted({str(row["profile"]) for row in inference})
    decisions = []
    for profile in profiles:
        native_metrics = [
            metric for _source, metric in CURVE_METRICS if index[(profile, metric, "cw_native_minus_ca_native")]
        ]
        common_metrics = [
            metric
            for _source, metric in CURVE_METRICS
            if index[(profile, metric, "cw_common_detector_minus_ca_common_detector")]
        ]
        uniform_full = index[(profile, "deadline_full_clear_fraction", "within_cw_native_minus_uniform")]
        passed = bool(native_metrics and common_metrics and uniform_full)
        decisions.append(
            {
                "profile": profile,
                "cw_native_minus_ca_native_metrics": native_metrics,
                "cw_common_detector_minus_ca_common_detector_metrics": common_metrics,
                "within_cw_native_minus_uniform_deadline_full": uniform_full,
                "all_three_conditions_satisfied": passed,
            }
        )
    return decisions, any(row["all_three_conditions_satisfied"] for row in decisions)


def _capacity_metrics(
    payloads: Sequence[Payload],
    evaluator: dict[int, dict[str, str]],
    trace: ScheduleTrace,
    capacities: Sequence[int],
) -> dict[str, float]:
    contacts = len(capacities)
    base = _metrics(
        [payload for payload in payloads if payload.arrival_contact + 1 < contacts],
        evaluator,
        trace,
        list(capacities),
    )
    full = _metrics(
        [payload for payload in payloads if payload.arrival_contact + 3 < contacts],
        evaluator,
        trace,
        list(capacities),
    )
    base["deadline_full_fraction"] = full["deadline_full_fraction"]
    base["deadline_full_native_value_fraction"] = full["deadline_full_native_value_fraction"]
    return base


def run_capacity_grid(config: dict[str, Any]) -> dict[str, Any]:
    _validate_protocol(config)
    _validate_capacity_schedulers()
    grid = config["network_grid"]
    protocol = config["protocol"]
    capacity = protocol["capacity_response"]
    inputs, identity = _load_inputs(config)
    arrivals = int(protocol["arrivals_per_contact"])
    target = float(protocol["target_mean_cloud_fraction"])
    headers = int(protocol["layer_header_bytes"])
    seeds = tuple(int(value) for value in capacity["codec_seeds"])
    backlogs = tuple(int(value) for value in capacity["backlog_seeds"])
    fractions = tuple(float(value) for value in capacity["capacity_fractions"])
    profiles = {str(name): [int(value) for value in shape] for name, shape in capacity["profiles"].items()}
    if (
        seeds != CODEC_SEEDS
        or backlogs != tuple(range(5))
        or fractions != (0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.25)
        or int(capacity["contacts"]) != 15
        or tuple(profiles) != ("physical", "outage_recovery")
        or profiles["physical"] != [int(value) for value in protocol["physical_contact_shape"]]
        or profiles["outage_recovery"] != [0, 4, 8, 12, 16, 20]
    ):
        raise ValueError("capacity-response grid differs from the registered experiment")
    resources = {}
    trials = []
    for seed in seeds:
        capture, achieved = _capture_volume(inputs[seed]["ca_valprop"], arrivals, target)
        storage = int(protocol["storage_capture_volumes"]) * capture
        resources[str(seed)] = {
            "capture_volume_bytes": capture,
            "storage_limit_bytes": storage,
            "achieved_cloud_fraction": achieved,
        }
        for profile, shape in profiles.items():
            for backlog in backlogs:
                sampled = _sample(inputs[seed]["ca_test"], len(shape), arrivals, backlog, target)
                sampling_id = _canonical_sha256(sampled)
                for fraction in fractions:
                    total = _stable_floor(fraction * len(shape) * capture)
                    capacities = _apportion(total, shape)
                    capacity_id = _canonical_sha256({"capacity": capacities, "storage": storage})
                    for objective in ("ca", "cw"):
                        trace_name = f"{objective}_test"
                        trace_rows = inputs[seed][trace_name]
                        for arm in CAPACITY_ARMS:
                            payloads, evaluator, scheduler = _capacity_arm(
                                arm,
                                trace_rows,
                                sampled,
                                arrivals,
                                identity["detector"],
                                headers,
                            )
                            trace = _normalize_full_contacts(scheduler(payloads, capacities, storage), payloads)
                            metrics = _capacity_metrics(payloads, evaluator, trace, capacities)
                            trials.append(
                                {
                                    "codec_seed": seed,
                                    "backlog_seed": backlog,
                                    "profile": profile,
                                    "capacity_fraction": fraction,
                                    "objective": objective,
                                    "arm": arm,
                                    "sampling_id": sampling_id,
                                    "trace_sha256": identity["digests"][f"{seed}.{trace_name}"],
                                    "resource_trace_sha256": identity["digests"][f"{seed}.ca_valprop"],
                                    "ordered_test_paths_sha256": identity["path_digests"]["test"],
                                    "ordered_valprop_paths_sha256": identity["path_digests"]["valprop"],
                                    "common_detector_sha256": identity["digests"]["common_detector"],
                                    "capacity_id": capacity_id,
                                    "contact_capacities_bytes": json.dumps(capacities, separators=(",", ":")),
                                    "total_capacity_bytes": total,
                                    "capture_volume_bytes": capture,
                                    "storage_limit_bytes": storage,
                                    **metrics,
                                }
                            )
    expected = len(seeds) * len(backlogs) * len(profiles) * len(fractions) * 2 * len(CAPACITY_ARMS)
    keys = {
        (
            row["codec_seed"],
            row["backlog_seed"],
            row["profile"],
            row["capacity_fraction"],
            row["objective"],
            row["arm"],
        )
        for row in trials
    }
    if expected != 3360 or len(trials) != expected or len(keys) != expected:
        raise RuntimeError("capacity-response grid did not close at 3,360 unique cells")
    for seed in seeds:
        for backlog in backlogs:
            for profile in profiles:
                for fraction in fractions:
                    paired = [
                        row
                        for row in trials
                        if row["codec_seed"] == seed
                        and row["backlog_seed"] == backlog
                        and row["profile"] == profile
                        and row["capacity_fraction"] == fraction
                    ]
                    if len({(row["sampling_id"], row["capacity_id"]) for row in paired}) != 1:
                        raise RuntimeError("capacity-response pairing drifted")
    outputs = grid["capacity_outputs"]
    raw_path = _root(config, outputs["raw_trials"])
    publication_path = _root(config, outputs["publication_capacity"])
    controls_path = _root(config, outputs["publication_controls"])
    inference_path = _root(config, outputs["inference"])
    thresholds_path = _root(config, outputs["thresholds"])
    quality_path = _root(config, outputs["publication_quality"])
    inference, thresholds, controls = _capacity_analysis(trials, fractions)
    decisions, contribution_supported = _capacity_decisions(inference)
    if len(inference) != 12 or len(thresholds) != 720 or len(controls) != 4:
        raise RuntimeError("capacity-response publication analysis did not close")
    _write_csv(raw_path, trials)
    _write_csv(publication_path, _capacity_aggregate(trials, fractions))
    _write_csv(controls_path, controls)
    _write_csv(inference_path, inference)
    _write_csv(thresholds_path, thresholds)
    _write_csv(quality_path, _quality_rows(identity["quality"]))
    summary = {
        "raw_rows": len(trials),
        "publication_rows": len(CAPACITY_SERIES) * len(fractions),
        "control_rows": len(controls),
        "inference_rows": len(inference),
        "threshold_rows": len(thresholds),
        "profile_success_decisions": decisions,
        "contribution_supported_by_any_profile": contribution_supported,
        "all_readouts_match_reported": identity["all_readouts_match_reported"],
        "paper_evidence_eligible": contribution_supported and identity["all_readouts_match_reported"],
        "quality": identity["quality"],
        "resources": resources,
        "raw_trials": str(raw_path),
        "publication_capacity": str(publication_path),
        "publication_controls": str(controls_path),
        "inference": str(inference_path),
        "thresholds": str(thresholds_path),
        "publication_quality": str(quality_path),
    }
    summary_path = _root(config, outputs["summary"])
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
