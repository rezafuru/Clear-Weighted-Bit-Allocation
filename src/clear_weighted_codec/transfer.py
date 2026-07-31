import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any

import numpy as np

from clear_weighted_codec.checkpoints import file_digest
from clear_weighted_codec.network_evaluation import _root
from clear_weighted_codec.results import _bd_rate


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"no rows to write: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _verified_path(config: dict[str, Any], path_value: str, expected_sha256: str) -> Path:
    if not path_value or len(expected_sha256) != 64:
        raise ValueError("transfer inputs require a path and SHA-256")
    path = _root(config, path_value)
    if file_digest(path) != expected_sha256:
        raise ValueError(f"transfer input identity differs: {path}")
    return path


def _field(rows: list[dict[str, str]], candidates: tuple[str, ...]) -> str:
    if not rows:
        raise ValueError("deletion input is empty")
    for candidate in candidates:
        if candidate in rows[0]:
            return candidate
    raise ValueError(f"deletion input lacks one of {candidates}")


def deletion_fraction(rows: list[dict[str, str]], threshold: float) -> tuple[float, float]:
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("deletion threshold must be finite and in [0, 1]")
    clear_key = _field(rows, ("clear_pixels", "clear_px_A_primary_complement", "clear_px_native"))
    predicted_key = _field(rows, ("predicted_cloud_fraction", "cloud_frac_pred_hard"))
    reference_key = _field(
        rows,
        ("reference_cloud_fraction", "cloud_frac_gt_A_primary_complement", "cloud_frac_gt_native"),
    )
    identifier = "path" if "path" in rows[0] else "image_id" if "image_id" in rows[0] else None
    if identifier and len({row[identifier] for row in rows}) != len(rows):
        raise ValueError("deletion input contains duplicate frames")
    clear = np.asarray([float(row[clear_key]) for row in rows], dtype=np.float64)
    predicted = np.asarray([float(row[predicted_key]) for row in rows], dtype=np.float64)
    reference = np.asarray([float(row[reference_key]) for row in rows], dtype=np.float64)
    if (
        not np.isfinite(clear).all()
        or not np.isfinite(predicted).all()
        or not np.isfinite(reference).all()
        or (clear < 0.0).any()
        or (predicted < 0.0).any()
        or (predicted > 1.0).any()
        or (reference < 0.0).any()
        or (reference > 1.0).any()
        or clear.sum() <= 0.0
    ):
        raise ValueError("deletion input contains invalid values")
    dropped = predicted > threshold
    deleted = float(clear[dropped].sum() / clear.sum())
    false_positive = float(clear[dropped & (reference <= threshold)].sum() / clear.sum())
    return deleted, false_positive


def _tilt_weights(cloud: np.ndarray, target: float) -> np.ndarray:
    target = min(max(target, float(cloud.min()) + 1.0e-6), float(cloud.max()) - 1.0e-6)

    def weighted_mean(theta: float) -> tuple[float, np.ndarray]:
        weights = np.exp(theta * (cloud - cloud.mean()))
        weights /= weights.sum()
        return float((weights * cloud).sum()), weights

    lower, upper = -60.0, 60.0
    lower_mean, _ = weighted_mean(lower)
    upper_mean, _ = weighted_mean(upper)
    if target <= lower_mean:
        return weighted_mean(lower)[1]
    if target >= upper_mean:
        return weighted_mean(upper)[1]
    weights = np.empty_like(cloud)
    for _ in range(100):
        midpoint = 0.5 * (lower + upper)
        mean, weights = weighted_mean(midpoint)
        if abs(mean - target) < 1.0e-9:
            break
        if mean < target:
            lower = midpoint
        else:
            upper = midpoint
    return weights


def deletion_ceiling(
    ground_truth_rows: list[dict[str, str]],
    detector_rows: list[dict[str, str]],
    *,
    targets: tuple[float, ...],
    thresholds: tuple[float, ...],
    seeds: tuple[int, ...],
    sample_count: int,
    patch_pixels: int,
) -> list[dict[str, Any]]:
    if len(ground_truth_rows) != 501 or len(detector_rows) != 501 or sample_count != 4000 or seeds != (0, 1, 2, 3, 4):
        raise ValueError("AllClear deletion protocol differs from the paper")
    ground = {row["path"]: row for row in ground_truth_rows}
    detector = {row["path"]: row for row in detector_rows}
    if len(ground) != 501 or len(detector) != 501 or ground.keys() != detector.keys():
        raise ValueError("AllClear deletion traces are not a unique paired population")
    paths = sorted(ground)
    cloud = np.asarray([float(ground[path]["cloud_fraction_gt"]) for path in paths])
    clear = np.asarray([float(ground[path]["clear_ratio"]) * patch_pixels for path in paths])
    predicted = np.asarray([float(detector[path]["cloud_frac_pred_hard"]) for path in paths])
    if not np.isfinite(cloud).all() or not np.isfinite(clear).all() or not np.isfinite(predicted).all():
        raise ValueError("AllClear deletion traces contain non-finite values")
    values: dict[tuple[float, float], list[float]] = {
        (threshold, target): [] for threshold in thresholds for target in targets
    }
    for seed in seeds:
        generator = np.random.default_rng(seed)
        for target in targets:
            indexes = generator.choice(len(paths), sample_count, replace=True, p=_tilt_weights(cloud, target))
            generator.permutation(sample_count)
            denominator = float(clear[indexes].sum())
            for threshold in thresholds:
                deleted = float(clear[indexes][predicted[indexes] > threshold].sum())
                values[threshold, target].append(deleted / denominator)
    labels = {0.5: "Earth+ Rule", 0.7: "CloudScout Rule"}
    return [
        {
            "drop_threshold": threshold,
            "rule_label": labels[threshold],
            "global_cloud_cover": target,
            "deleted_clear_frac_mean": float(np.mean(values[threshold, target])),
            "deleted_clear_frac_backlog_std": float(np.std(values[threshold, target], ddof=1)),
            "n_backlog_seeds": len(seeds),
        }
        for threshold in thresholds
        for target in targets
    ]


def transfer_bdrate(
    payload: dict[str, Any], key: str, anchors: tuple[int, ...], seeds: tuple[int, ...]
) -> tuple[float, float, int]:
    record = payload.get(key)
    if (
        not isinstance(record, dict)
        or tuple(record.get("anchors", ())) != anchors
        or tuple(record.get("seeds", ())) != seeds
    ):
        raise ValueError(f"incomplete frozen-transfer grid: {key}")
    per_seed = record.get("per_seed")
    if (
        not isinstance(per_seed, list)
        or {int(row["seed"]) for row in per_seed} != set(seeds)
        or len(per_seed) != len(seeds)
    ):
        raise ValueError(f"invalid frozen-transfer seeds: {key}")
    values = []
    for seed in seeds:
        row = next(item for item in per_seed if int(item["seed"]) == seed)
        method = [(float(quality), float(rate)) for quality, rate in row["cloud_aware"]]
        reference = [(float(quality), float(rate)) for quality, rate in row["cloud_agnostic"]]
        if len(method) != len(anchors) or len(reference) != len(anchors):
            raise ValueError(f"incomplete frozen-transfer anchors: {key}, seed {seed}")
        value = _bd_rate(method, reference, 2048, "trapezoid")[0]
        if not math.isclose(value, float(row["bdrate"]), rel_tol=0.0, abs_tol=1.0e-10):
            raise ValueError(f"frozen-transfer per-seed value differs: {key}, seed {seed}")
        values.append(value)
    from scipy.stats import t

    mean = statistics.fmean(values)
    ci95 = float(t.ppf(0.975, len(values) - 1)) * statistics.stdev(values) / math.sqrt(len(values))
    if not math.isclose(mean, float(record["bdrate_mean"]), rel_tol=0.0, abs_tol=1.0e-10):
        raise ValueError(f"frozen-transfer mean differs: {key}")
    if not math.isclose(ci95, float(record["bdrate_ci95"]), rel_tol=0.0, abs_tol=1.0e-10):
        raise ValueError(f"frozen-transfer interval differs: {key}")
    return float(record["bdrate_mean"]), float(record["bdrate_ci95"]), len(values)


def run_transfer(config: dict[str, Any]) -> dict[str, Any]:
    experiment = config["transfer"]
    cloudsen_path = _verified_path(
        config, experiment["cloudsen_deletion_input"], experiment["cloudsen_deletion_sha256"]
    )
    ground_path = _verified_path(
        config, experiment["allclear_ground_truth_input"], experiment["allclear_ground_truth_sha256"]
    )
    detector_path = _verified_path(
        config, experiment["allclear_detector_input"], experiment["allclear_detector_sha256"]
    )
    rd_path = _verified_path(config, experiment["rate_distortion_input"], experiment["rate_distortion_sha256"])
    cloudsen_rows = _rows(cloudsen_path)
    if len(cloudsen_rows) != 975:
        raise ValueError("CloudSEN12+ transfer requires 975 frames")
    rd_payload = json.loads(rd_path.read_text(encoding="utf-8"))
    anchors = tuple(int(value) for value in experiment["anchors"])
    seeds = tuple(int(value) for value in experiment["codec_seeds"])
    allclear = {row["method"]: row for row in _rows(_root(config, experiment["allclear_deletion_result"]))}
    output = []
    dataset_keys = {"AllClear": "AllClear test", "CloudSEN12+": "CloudSEN12 test (frozen)"}
    for dataset, key in dataset_keys.items():
        for method, threshold in (("CloudScout Rule", 0.7), ("Earth+ Rule", 0.5)):
            if dataset == "AllClear":
                row = allclear[method]
                value = float(row["deleted_clear_fraction"])
                secondary = float(row["false_positive_component"])
            else:
                value, secondary = deletion_fraction(cloudsen_rows, threshold)
            output.append(
                {
                    "dataset": dataset,
                    "metric": "capture_deletion",
                    "method": method,
                    "threshold": threshold,
                    "value": value,
                    "secondary_value": secondary,
                    "ci95": "",
                    "n_seeds": "",
                    "anchors": "",
                }
            )
        value, ci95, count = transfer_bdrate(rd_payload, key, anchors, seeds)
        output.append(
            {
                "dataset": dataset,
                "metric": "bdrate_vs_cloud_agnostic",
                "method": "clear_weighted",
                "threshold": "",
                "value": value,
                "secondary_value": "",
                "ci95": ci95,
                "n_seeds": count,
                "anchors": ",".join(str(anchor) for anchor in anchors),
            }
        )
    ceiling = deletion_ceiling(
        _rows(ground_path),
        _rows(detector_path),
        targets=tuple(float(value) for value in experiment["deletion_cloud_covers"]),
        thresholds=(0.5, 0.7),
        seeds=tuple(int(value) for value in experiment["backlog_seeds"]),
        sample_count=int(experiment["backlog_frames"]),
        patch_pixels=int(experiment["patch_pixels"]),
    )
    output_path = _root(config, experiment["output"])
    ceiling_path = _root(config, experiment["deletion_ceiling_output"])
    _write(output_path, output)
    _write(ceiling_path, ceiling)
    return {"rows": len(output), "output": str(output_path), "deletion_ceiling": str(ceiling_path)}
