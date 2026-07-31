import csv
import json
import math
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np


def mean_finite(rows: list[dict[str, Any]], key: str) -> tuple[float, int]:
    values = [float(row[key]) for row in rows if math.isfinite(float(row[key]))]
    if not values:
        return math.nan, 0
    return statistics.fmean(values), len(values)


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"no rows to write: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _curve(points: list[tuple[float, float]]) -> tuple[Any, Any]:
    from scipy.interpolate import PchipInterpolator

    ordered = sorted(points)
    quality = np.asarray([point[0] for point in ordered], dtype=np.float64)
    rate = np.asarray([point[1] for point in ordered], dtype=np.float64)
    if len(points) < 2 or np.any(np.diff(quality) <= 0.0) or np.any(rate <= 0.0):
        raise ValueError(f"invalid rate-distortion curve: {ordered}")
    return quality, PchipInterpolator(quality, np.log10(rate))


def _bd_rate(
    method_points: list[tuple[float, float]],
    reference_points: list[tuple[float, float]],
    integration_samples: int = 2048,
    estimator: str = "trapezoid",
) -> tuple[float, float, float]:
    method_quality, method_curve = _curve(method_points)
    reference_quality, reference_curve = _curve(reference_points)
    lower = float(max(method_quality.min(), reference_quality.min()))
    upper = float(min(method_quality.max(), reference_quality.max()))
    if upper <= lower:
        raise ValueError(
            f"rate-distortion curves do not overlap: method={method_quality}, reference={reference_quality}"
        )
    grid = np.linspace(lower, upper, integration_samples)
    difference = method_curve(grid) - reference_curve(grid)
    if estimator == "trapezoid":
        average_log_rate = float(np.trapz(difference, grid) / (upper - lower))
    elif estimator == "grid_mean":
        average_log_rate = float(np.mean(difference))
    else:
        raise ValueError(f"unsupported BD-rate estimator: {estimator}")
    return (10.0**average_log_rate - 1.0) * 100.0, lower, upper


def aggregate_rd(config: dict[str, Any]) -> dict[str, Any]:
    sweep = config["sweep"]
    output_root = Path(config["_project_root"]) / sweep["output_root"]
    points: dict[tuple[str, int], list[tuple[int, float, float]]] = {}
    rd_rows = []
    for arm_name, arm in sweep["arms"].items():
        for seed in arm.get("seeds", sweep["seeds"]):
            for rate in arm["rate_weights"]:
                path = output_root / arm_name / f"rd{rate}" / f"seed{seed}.summary.json"
                if not path.is_file():
                    raise FileNotFoundError(f"evaluation summary is absent: {path}")
                summary = json.loads(path.read_text(encoding="utf-8"))
                if (
                    summary["images"] != int(config["aggregation"]["expected_images"])
                    or summary["real_bytes"] is not True
                ):
                    raise ValueError(f"evaluation summary violates the real-byte contract: {path}")
                quality = float(summary["psnr_clear_db"])
                rate_value = float(summary["bpp_real"])
                if not math.isfinite(quality) or not math.isfinite(rate_value):
                    raise ValueError(f"non-finite rate-distortion point: {path}")
                points.setdefault((arm_name, int(seed)), []).append((int(rate), quality, rate_value))
                rd_rows.append(
                    {
                        "arm": arm_name,
                        "method": arm["label"],
                        "seed": seed,
                        "rate_weight": rate,
                        "split": summary["split"],
                        "images": summary["images"],
                        "bpp_real": rate_value,
                        "psnr_clear_db": quality,
                        "psnr_cloud_db": summary["psnr_cloud_db"],
                        "psnr_all_db": summary["psnr_all_db"],
                    }
                )
    per_seed_rows = []
    aggregate_rows = []
    quality_floor = float(config["aggregation"]["reference_quality_floor_db"])
    for comparison in sweep["comparisons"]:
        values: list[float] = []
        method_seeds = sweep["arms"][comparison["method_arm"]].get("seeds", sweep["seeds"])
        shared_reference: list[tuple[float, float]] | None = None
        if "reference_arm" in comparison:
            reference_seeds = sweep["arms"][comparison["reference_arm"]].get("seeds", sweep["seeds"])
            comparison_seeds = sorted(set(method_seeds) & set(reference_seeds))
        else:
            reference_rows = _rows(Path(config["_project_root"]) / comparison["reference_result"])
            engine_rows = [row for row in reference_rows if row["engine"] == comparison["reference_engine"]]
            if len(engine_rows) != int(comparison["reference_rows"]):
                raise ValueError(f"retained reference row count differs: {comparison['reference_engine']}")
            shared_reference = [
                (float(row["psnr_clear_db"]), float(row["bpp_real"]))
                for row in engine_rows
                if float(row["psnr_clear_db"]) >= quality_floor
            ]
            if len(shared_reference) != int(comparison["reference_points"]):
                raise ValueError(f"retained reference curve is incomplete: {comparison['reference_engine']}")
            comparison_seeds = sorted(method_seeds)
        anchor_counts: set[int] = set()
        for seed in comparison_seeds:
            method_rates = set(comparison.get("method_rates", sweep["arms"][comparison["method_arm"]]["rate_weights"]))
            method_points = [
                (quality, rate_value)
                for rate, quality, rate_value in points[(comparison["method_arm"], int(seed))]
                if rate in method_rates
            ]
            if shared_reference is None:
                reference_rates = set(
                    comparison.get("reference_rates", sweep["arms"][comparison["reference_arm"]]["rate_weights"])
                )
                reference_points = [
                    (quality, rate_value)
                    for rate, quality, rate_value in points[(comparison["reference_arm"], int(seed))]
                    if rate in reference_rates and quality >= quality_floor
                ]
            else:
                reference_points = shared_reference
            anchor_counts.add(len(method_points))
            value, lower, upper = _bd_rate(
                method_points,
                reference_points,
                int(comparison.get("integration_samples", config["aggregation"]["integration_samples"])),
                comparison.get("estimator", config["aggregation"]["estimator"]),
            )
            values.append(value)
            per_seed_rows.append(
                {
                    "method": comparison["method"],
                    "reference": comparison["reference"],
                    "seed": seed,
                    "method_points": len(method_points),
                    "reference_points": len(reference_points),
                    "quality_overlap_low_db": lower,
                    "quality_overlap_high_db": upper,
                    "byte_change_pct": value,
                }
            )
        if len(anchor_counts) != 1:
            raise ValueError(f"method anchor count differs across seeds: {comparison['method']}")
        mean = statistics.fmean(values)
        deviation = statistics.stdev(values)
        ci95 = None
        if len(values) >= int(config["aggregation"]["minimum_ci_seeds"]):
            from scipy.stats import t

            critical = float(comparison.get("ci95_t_critical", t.ppf(0.975, len(values) - 1)))
            ci95 = critical * deviation / math.sqrt(len(values))
        aggregate_rows.append(
            {
                "method": comparison["method"],
                "reference": comparison["reference"],
                "anchor_count": anchor_counts.pop(),
                "split": config["evaluation"]["split"],
                "byte_change_pct": mean,
                "ci95_pct": ci95,
                "n_seeds": len(values),
            }
        )
    rd_output = Path(config["_project_root"]) / config["aggregation"]["rd_output"]
    per_seed_output = Path(config["_project_root"]) / config["aggregation"]["per_seed_output"]
    bdrate_output = Path(config["_project_root"]) / config["aggregation"]["bdrate_output"]
    _write_rows(rd_output, rd_rows)
    _write_rows(per_seed_output, per_seed_rows)
    _write_rows(bdrate_output, aggregate_rows)
    return {
        "rate_distortion_rows": len(rd_rows),
        "comparisons": len(aggregate_rows),
        "rd_output": str(rd_output),
        "per_seed_output": str(per_seed_output),
        "bdrate_output": str(bdrate_output),
    }


def _expected_rows(
    rows: list[dict[str, str]],
    expected: Mapping[Any, Sequence[float]],
    keys: tuple[str, ...],
    fields: tuple[str, ...],
) -> None:
    actual = {tuple(row[key] for key in keys): tuple(float(row[field]) for field in fields) for row in rows}
    if actual != expected:
        raise ValueError("retained values differ from the paper")


def verify_paper_results(results_dir: str | Path) -> dict[str, Any]:
    root = Path(results_dir)
    compression = _rows(root / "compression_headline.csv")
    deletion = _rows(root / "capture_deletion.csv")
    deletion_ceiling = _rows(root / "figures" / "deletion_ceiling.csv")
    bdrate = _rows(root / "bdrate.csv")
    transfer = _rows(root / "transfer.csv")
    regions = _rows(root / "region_sensitivity.csv")
    codelength = _rows(root / "codelength_ratio.csv")
    systems = _rows(root / "system_measurements.csv")
    fused = _rows(root / "system_fused_p99.csv")
    stages = _rows(root / "system_stage_trace.csv")
    energy = _rows(root / "system_energy_trace.csv")
    survivor = _rows(root / "figures" / "survivor.csv")
    progressive = _rows(root / "network" / "progressive_capacity.csv")
    inference = _rows(root / "network" / "capacity_inference.csv")
    quality = _rows(root / "network" / "network_quality.csv")
    dpmw = _rows(root / "network" / "dpmw_capacity.csv")
    contrasts = _rows(root / "network" / "dpmw_contrasts.csv")
    mechanism = _rows(root / "network" / "dpmw_mechanism.csv")
    utilization = _rows(root / "network" / "dpmw_utilization.csv")
    references = _rows(root / "network" / "dpmw_references.csv")
    oracle = _rows(root / "network" / "dpmw_oracle.csv")
    bootstrap = _rows(root / "network" / "dpmw_bootstrap.csv")
    progressive_quality = _rows(root / "network" / "progressive_quality.csv")
    readout = _rows(root / "network" / "readout_accuracy.csv")
    ablation = _rows(root / "network" / "dpmw_ablation.csv")

    dimensions = {
        "compression": (len(compression), 5),
        "deletion": (len(deletion), 4),
        "deletion_ceiling": (len(deletion_ceiling), 12),
        "bdrate": (len(bdrate), 5),
        "transfer": (len(transfer), 6),
        "region_sensitivity": (len(regions), 8),
        "codelength_ratio": (len(codelength), 2),
        "systems": (len(systems), 2),
        "fused": (len(fused), 1),
        "stages": (len(stages), 4),
        "energy": (len(energy), 12),
        "survivor": (len(survivor), 12),
        "baseline_rd": (len(_rows(root / "baseline_rd.csv")), 23),
        "bdrate_basis": (len(_rows(root / "bdrate_basis.csv")), 40),
        "progressive": (len(progressive), 35),
        "inference": (len(inference), 3),
        "quality": (len(quality), 1),
        "dpmw": (len(dpmw), 12),
        "contrasts": (len(contrasts), 5),
        "mechanism": (len(mechanism), 12),
        "utilization": (len(utilization), 3),
        "references": (len(references), 6),
        "oracle": (len(oracle), 1),
        "bootstrap": (len(bootstrap), 1),
        "progressive_quality": (len(progressive_quality), 1),
        "readout": (len(readout), 2),
        "ablation": (len(ablation), 1),
    }
    wrong = {name: actual for name, (actual, expected) in dimensions.items() if actual != expected}
    if wrong:
        raise ValueError(f"retained result dimensions differ from the paper: {wrong}")

    expected_compression = {
        "100": (0.008867, 40.096, 28.137),
        "300": (0.016442, 41.664, 30.488),
        "550": (0.023014, 42.493, 31.538),
        "1000": (0.034447, 43.231, 33.329),
        "3000": (0.066189, 44.971, 34.161),
    }
    _expected_rows(
        compression,
        {(rate,): values for rate, values in expected_compression.items()},
        ("rate_weight",),
        ("bpp_real", "psnr_clear_db", "psnr_cloud_db"),
    )
    expected_deletion = {
        ("keep-and-grade",): (0.0,),
        ("CloudScout Rule",): (0.053589214097470694,),
        ("Earth+ Rule",): (0.09761161263314165,),
        ("Wang 2024",): (0.073547,),
    }
    _expected_rows(deletion, expected_deletion, ("method",), ("deleted_clear_fraction",))

    fused_row = fused[0]
    expected_fused = {
        "target_ms": 33.0,
        "p99_before_ms": 47.03409316018224,
        "p99_after_ms": 19.88942959345877,
        "latency_reduction_pct": 57.71273929801922,
        "j_per_frame_before": 0.1482521012531089,
        "j_per_frame_after": 0.10316668451640067,
        "energy_reduction_pct": 30.411317179062756,
    }
    if any(
        not math.isclose(float(fused_row[field]), expected, rel_tol=0.0, abs_tol=1.0e-12)
        for field, expected in expected_fused.items()
    ):
        raise ValueError("fused onboard result differs from the paper")
    if {(row["device"], row["power_mode"]) for row in systems} != {("agx1", "MAXN"), ("nano1", "15W")}:
        raise ValueError("onboard measurement cells differ from the paper")
    if any(row["encoder_size"] != "full" or row["meets_33ms_after"] != "true" for row in systems):
        raise ValueError("onboard measurement protocol differs from the paper")
    expected_systems = {
        ("agx1", "MAXN"): (23.63588137179613, 6.049176588654518, 26.951, 0.03616816791663449, 0.01830439237888173),
        ("nano1", "15W"): (46.00774098932743, 19.58879904448986, 13.411, 0.1482521012531089, 0.10316668451640067),
    }
    _expected_rows(
        systems,
        expected_systems,
        ("device", "power_mode"),
        (
            "component_sum_before_ms",
            "component_sum_after_ms",
            "component_margin_after_ms",
            "j_per_frame_before",
            "j_per_frame_after",
        ),
    )
    expected_stages = {
        ("agx1", "MAXN", "baseline"): (22.448991775512695, 10.373327732086182),
        ("agx1", "MAXN", "optimized"): (4.8458240032196045, 10.349440097808838),
        ("nano1", "15W", "baseline"): (44.25747108459473, 36.87251281738281),
        ("nano1", "15W", "optimized"): (17.757567405700684, 36.8535213470459),
    }
    _expected_rows(
        stages,
        expected_stages,
        ("device", "power_mode", "execution"),
        ("nn_encode_ms", "detector_ms"),
    )
    expected_survivor = {
        ("agx1", "MAXN", "0.0"): (6.049176588654518, 10.858414269983768),
        ("agx1", "MAXN", "0.2"): (6.049176588654518, 11.966048297286033),
        ("agx1", "MAXN", "0.4"): (6.049176588654518, 13.0736823245883),
        ("agx1", "MAXN", "0.6"): (6.049176588654518, 14.181316351890564),
        ("agx1", "MAXN", "0.8"): (6.049176588654518, 15.28895037919283),
        ("agx1", "MAXN", "1.0"): (6.049176588654518, 16.396584406495094),
        ("nano1", "15W", "0.0"): (19.58879904448986, 37.636763237416744),
        ("nano1", "15W", "0.2"): (19.58879904448986, 41.39907133877277),
        ("nano1", "15W", "0.4"): (19.58879904448986, 45.161379440128805),
        ("nano1", "15W", "0.6"): (19.58879904448986, 48.92368754148483),
        ("nano1", "15W", "0.8"): (19.58879904448986, 52.685995642840865),
        ("nano1", "15W", "1.0"): (19.58879904448986, 56.44830374419689),
    }
    _expected_rows(
        survivor,
        expected_survivor,
        ("device", "power_mode", "survivor_fraction"),
        ("keep_and_grade_ms", "detect_then_drop_ms"),
    )

    expected_bdrate = {
        ("cloud-aware improved-checkerboard", "cloud-agnostic improved-checkerboard"): (
            -38.99041933978217,
            7.377500039813618,
        ),
        ("cloud-aware improved-checkerboard", "ELIC cloud-agnostic"): (-47.819686225003124, 7.401300431997591),
        ("cloud-aware improved-checkerboard", "Minnen 2018 mean cloud-agnostic"): (
            -42.04483253748908,
            6.41681990337857,
        ),
        ("cloud-aware improved-checkerboard", "JPEG2000"): (-62.179020196964515, 4.742446546409159),
        ("cloud-agnostic improved-checkerboard", "ELIC cloud-agnostic"): (-13.724276465166907, 4.0543977131429365),
    }
    _expected_rows(bdrate, expected_bdrate, ("method", "reference"), ("byte_change_pct", "ci95_pct"))
    expected_regions = {
        ("clear-weighted", "gt"): (-50.199562898317, 6.4271451883567146),
        ("clear-weighted", "dil1"): (-51.51665449182323, 6.6611095702003595),
        ("clear-weighted", "dil2"): (-52.65965262445184, 6.639370566368338),
        ("clear-weighted", "omcm"): (-43.7145727015036, 9.571934207219154),
        ("cloud-agnostic", "gt"): (-15.984036454695937, 4.461641206095808),
        ("cloud-agnostic", "dil1"): (-15.922749001223067, 4.328317008952276),
        ("cloud-agnostic", "dil2"): (-15.985694874699197, 4.340159767797797),
        ("cloud-agnostic", "omcm"): (-16.235553028988225, 4.973802103127388),
    }
    _expected_rows(regions, expected_regions, ("method", "region"), ("byte_change_pct", "ci95_pct"))
    expected_codelength = {
        ("clear-weighted", "300"): (5.094028972724754, 0.5060026762115021),
        ("cloud-agnostic", "300"): (0.5171002492803362, 0.02046448646577559),
    }
    _expected_rows(
        codelength,
        expected_codelength,
        ("method", "rate_weight"),
        ("clear_to_cloud_ratio", "ci95"),
    )

    expected_transfer = {
        ("AllClear", "capture_deletion", "CloudScout Rule"): (0.053589214097470694, 0.030806761785079465),
        ("AllClear", "capture_deletion", "Earth+ Rule"): (0.09761161263314165, 0.0472633647512646),
        ("AllClear", "bdrate_vs_cloud_agnostic", "clear_weighted"): (-37.63258187057744, 4.6309813633038335),
        ("CloudSEN12+", "capture_deletion", "CloudScout Rule"): (0.21189889320707464, 0.16946542910425164),
        ("CloudSEN12+", "capture_deletion", "Earth+ Rule"): (0.287443036324271, 0.1780444062973375),
        ("CloudSEN12+", "bdrate_vs_cloud_agnostic", "clear_weighted"): (-26.40332874018248, 4.985511308196838),
    }
    actual_transfer = {}
    for row in transfer:
        secondary = row["secondary_value"] if row["metric"] == "capture_deletion" else row["ci95"]
        actual_transfer[(row["dataset"], row["metric"], row["method"])] = (float(row["value"]), float(secondary))
    if actual_transfer.keys() != expected_transfer.keys() or any(
        not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1.0e-12)
        for key in expected_transfer
        for actual, expected in zip(actual_transfer[key], expected_transfer[key], strict=True)
    ):
        raise ValueError("frozen-transfer values differ from the paper")

    ceiling_90 = {row["rule_label"]: row for row in deletion_ceiling if float(row["global_cloud_cover"]) == 0.9}
    expected_ceiling = {
        "CloudScout Rule": (0.21411828960295978, 0.01679257189071562, 5),
        "Earth+ Rule": (0.30444578726191757, 0.018421163501610344, 5),
    }
    if ceiling_90.keys() != expected_ceiling.keys() or any(
        not math.isclose(
            float(ceiling_90[label]["deleted_clear_frac_mean"]),
            expected[0],
            rel_tol=0.0,
            abs_tol=1.0e-15,
        )
        or not math.isclose(
            float(ceiling_90[label]["deleted_clear_frac_backlog_std"]),
            expected[1],
            rel_tol=0.0,
            abs_tol=1.0e-15,
        )
        or int(ceiling_90[label]["n_backlog_seeds"]) != expected[2]
        for label, expected in expected_ceiling.items()
    ):
        raise ValueError("capture-deletion uncertainty differs from the paper")

    expected_references = {
        "Offline upper bound": (math.nan, 0.998896631392098),
        "Density / deadline slack": (0.8403711905563146, 0.8572128730026143),
        "Value / residual full chain": (0.832671407339028, 0.856386103798233),
        "Native value": (0.8074345469445856, 0.8373278000266303),
        "DPMW": (0.8647385754769944, 0.8350773203736502),
        "Earliest deadline first": (0.8019533702034194, 0.7221206311841728),
    }
    for row in references:
        expected_usable, expected_full = expected_references.pop(row["policy_or_bound"])
        usable = math.nan if not row["deadline_usable_fraction"] else float(row["deadline_usable_fraction"])
        if (
            (not (math.isnan(expected_usable) and math.isnan(usable)) and usable != expected_usable)
            or float(row["deadline_full_fraction"]) != expected_full
            or int(row["cells"]) != 120
        ):
            raise ValueError(f"reference-policy value differs: {row['policy_or_bound']}")
    if expected_references:
        raise ValueError("reference-policy table is incomplete")

    oracle_row = oracle[0]
    if (
        int(oracle_row["cells"]) != 240
        or int(oracle_row["optimal_status_count"]) != 240
        or float(oracle_row["max_mip_gap"]) != 9.248228876522613e-07
        or float(oracle_row["outage_dpmw_to_bound_ratio"]) != 0.8359997362388305
        or float(oracle_row["fixed_to_bound_gap_closed_fraction"]) != 0.7348975473038661
    ):
        raise ValueError("offline-bound evidence differs from the paper")
    bootstrap_row = bootstrap[0]
    if (
        bootstrap_row["comparator"] != "fixed_two_stage"
        or float(bootstrap_row["observed_gain"]) != 0.45412786130070426
        or float(bootstrap_row["ci95_lower"]) != 0.3731309492654239
        or float(bootstrap_row["ci95_upper"]) != 0.5020999038745533
        or int(bootstrap_row["replicates"]) != 100000
        or int(bootstrap_row["seed"]) != 20260801
    ):
        raise ValueError("scheduler bootstrap differs from the paper")

    progressive_row = progressive_quality[0]
    expected_progressive = (44.62766624639244, 46.5097461945185, 1.8820799481260653, 0.6593663842795069)
    if (
        tuple(
            float(progressive_row[field])
            for field in (
                "base_clear_psnr_db",
                "full_clear_psnr_db",
                "base_to_full_loss_db",
                "base_to_full_wire_fraction",
            )
        )
        != expected_progressive
    ):
        raise ValueError("progressive base-quality evidence differs from the paper")
    expected_readout = {
        ("native_readout",): (0.8521553945589126, 6819.588217672214, 0.10405865810657065),
        ("standalone_detector",): (0.8869959800615965, 6130.747211352741, 0.09354777849354158),
    }
    _expected_rows(readout, expected_readout, ("score",), ("spearman", "mae_pixels", "normalized_mae"))

    def progressive_curve(key: str) -> tuple[np.ndarray, np.ndarray]:
        selected = sorted(
            (row for row in progressive if row["series_key"] == key),
            key=lambda row: float(row["capacity_fraction"]),
        )
        return (
            np.asarray([float(row["capacity_fraction"]) for row in selected]),
            np.asarray([float(row["mean_clear_fraction"]) for row in selected]),
        )

    expected_auc = {
        ("cw_native", "ca_native"): 20.24797366369571,
        ("cw_common", "ca_common"): 20.926759047885714,
        ("cw_native", "cw_uniform"): 3.1554462128023806,
    }
    for (method, reference), expected in expected_auc.items():
        capacity, method_values = progressive_curve(method)
        reference_capacity, reference_values = progressive_curve(reference)
        if not np.array_equal(capacity, reference_capacity):
            raise ValueError("progressive capacity grids differ")
        actual = 100.0 * float(np.trapz(method_values - reference_values, capacity)) / float(capacity[-1] - capacity[0])
        if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1.0e-12):
            raise ValueError("progressive capacity result differs from the paper")
    primary_inference = next(row for row in inference if row["contrast"] == "cw_native_minus_ca_native")
    if (
        float(primary_inference["mean_normalized_auc_delta"]) != 0.2024797366370161
        or float(primary_inference["one_sided_l95"]) != 0.17414410867725846
        or primary_inference["cell_satisfies_success_condition"] != "True"
    ):
        raise ValueError("capacity inference differs from the paper")
    quality_row = quality[0]
    if (
        quality_row["split"] != "validation"
        or int(quality_row["pooled_ca_full_progressive_wire_bytes"]) != 2_215_496
        or int(quality_row["pooled_cw_full_progressive_wire_bytes"]) != 1_750_752
        or float(quality_row["four_seed_absolute_gap_db"]) > 0.15
    ):
        raise ValueError("network quality match differs from the paper")

    contrast_index = {row["row_key"]: row for row in contrasts}
    expected_contrasts = {
        "interrupted_full_vs_fixed": (45.4127861301, 35.945708024),
        "interrupted_full_vs_interleave": (74.7710080912, 65.7203503895),
        "interruption_specific_full_did": (9.65875435603, 8.4287222745),
        "interrupted_usable_vs_fixed": (5.22036517624, 2.88222444766),
        "matched_control_usable_vs_fixed": (-1.991404934153537, None),
    }
    actual_contrasts = {
        key: (float(row["gain_pp"]), float(row["lower_bound_pp"]) if row["lower_bound_pp"] else None)
        for key, row in contrast_index.items()
    }
    if actual_contrasts != expected_contrasts:
        raise ValueError("DPMW contrasts differ from the paper")
    if any(float(row["capacity_utilization"]) != 0.9971932680297041 for row in utilization):
        raise ValueError("interrupted utilization differs from the paper")
    if any(row["clock_policy"] != "max" or row["encoder_size"] != "full" for row in stages):
        raise ValueError("system traces contain unreported cells")
    expected_energy_ratios = {
        ("agx1", "MODE_50W", "full"): 2.6074800788759966,
        ("agx1", "MAXN", "full"): 2.618014208354626,
        ("agx1", "MODE_50W", "half"): 4.532235203515221,
        ("agx1", "MAXN", "half"): 4.579296168317978,
        ("agx1", "MODE_50W", "quarter"): 6.779272892944552,
        ("agx1", "MAXN", "quarter"): 6.761545941719083,
        ("nano1", "MAXN_SUPER", "full"): 2.2134123733189868,
        ("nano1", "15W", "full"): 2.3058595972277884,
        ("nano1", "MAXN_SUPER", "half"): 4.405474832548791,
        ("nano1", "15W", "half"): 4.562672977980997,
        ("nano1", "MAXN_SUPER", "quarter"): 6.257448211634355,
        ("nano1", "15W", "quarter"): 6.500228215137319,
    }
    actual_energy_ratios = {
        (row["device"], row["power_mode"], row["encoder_size"]): (
            float(row["detector_j_net"]) / float(row["keep_and_grade_j_net"])
        )
        for row in energy
    }
    if actual_energy_ratios != expected_energy_ratios or any(
        row["clock_policy"] != "max" or row["execution"] != "optimized" for row in energy
    ):
        raise ValueError("energy comparison differs from the paper")
    energy_ratios = [float(row["detector_j_net"]) / float(row["keep_and_grade_j_net"]) for row in energy]
    if not math.isclose(min(energy_ratios), 2.2134123733189868) or not math.isclose(
        max(energy_ratios), 6.779272892944552
    ):
        raise ValueError("detector-to-encoder energy ratios differ from the paper")
    expected_ablation = {
        ("aggregate_deadline_pressure",): (
            120.0,
            0.8647385754769944,
            0.8716171001695658,
            0.8350773203736502,
            0.8364509823682152,
        )
    }
    _expected_rows(
        ablation,
        expected_ablation,
        ("component",),
        ("cells", "dpmw_usable_fraction", "local_usable_fraction", "dpmw_full_fraction", "local_full_fraction"),
    )
    return {"status": "verified", "released_result_tables": len(dimensions)}


def paper_summary(results_dir: str | Path) -> dict[str, Any]:
    root = Path(results_dir)
    fused = _rows(root / "system_fused_p99.csv")[0]
    return {
        "byte_change_pct": {
            f"{row['method']} vs {row['reference']}": float(row["byte_change_pct"])
            for row in _rows(root / "bdrate.csv")
        },
        "fused_p99_ms": {
            "before": float(fused["p99_before_ms"]),
            "after": float(fused["p99_after_ms"]),
        },
        "dpmw_gain_pp": {
            row["row_key"]: float(row["gain_pp"]) for row in _rows(root / "network" / "dpmw_contrasts.csv")
        },
    }
