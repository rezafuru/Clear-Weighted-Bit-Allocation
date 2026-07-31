import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from clear_weighted_codec.checkpoints import file_digest
from clear_weighted_codec.network_evaluation import _root


def quantized_cdf_codelengths(
    symbols: list[int],
    indexes: list[int],
    quantized_cdf: np.ndarray,
    cdf_lengths: np.ndarray,
    offsets: np.ndarray,
) -> tuple[np.ndarray, int]:
    symbol_array = np.asarray(symbols, dtype=np.int64)
    index_array = np.asarray(indexes, dtype=np.int64)
    values = symbol_array - offsets[index_array]
    maximum = cdf_lengths[index_array] - 2
    escaped = (values < 0) | (values >= maximum)
    clipped = np.clip(values, 0, maximum - 1)
    frequencies = quantized_cdf[index_array, clipped + 1] - quantized_cdf[index_array, clipped]
    if (frequencies <= 0).any():
        raise ValueError("quantized CDF contains a non-positive frequency")
    return 16.0 - np.log2(frequencies.astype(np.float64)), int(escaped.sum())


def scoring_regions(
    ground_truth_clear: np.ndarray,
    ground_truth_cloud: np.ndarray,
    omnicloudmask: np.ndarray,
) -> dict[str, np.ndarray]:
    from scipy import ndimage

    clear = ground_truth_clear.astype(bool)
    cloud = ground_truth_cloud.astype(bool)
    valid = clear | cloud
    structure = ndimage.generate_binary_structure(2, 2)
    regions = {"gt": clear, "omcm": omnicloudmask == 0}
    for iterations in (1, 2):
        dilated = ndimage.binary_dilation(cloud, structure, iterations=iterations)
        regions[f"dil{iterations}"] = valid & ~dilated
    return {name: value.astype(np.float32) for name, value in regions.items()}


def _verified_path(config: dict[str, Any], path_value: str, expected_sha256: str) -> Path:
    if not path_value or len(expected_sha256) != 64:
        raise ValueError("analysis inputs require a path and SHA-256")
    path = _root(config, path_value)
    if file_digest(path) != expected_sha256:
        raise ValueError(f"analysis input identity differs: {path}")
    return path


def _summary(values: list[float]) -> tuple[float, float]:
    if len(values) != 4 or not all(math.isfinite(value) for value in values):
        raise ValueError("reported analysis requires four finite seed values")
    from scipy.stats import t

    mean = float(np.mean(np.asarray(values, dtype=np.float64)))
    ci95 = float(t.ppf(0.975, 3)) * float(np.std(values, ddof=1)) / math.sqrt(4)
    return mean, ci95


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_reported_analyses(config: dict[str, Any]) -> dict[str, Any]:
    analysis = config["analysis"]
    codelength_path = _verified_path(config, analysis["codelength_input"], analysis["codelength_sha256"])
    region_path = _verified_path(config, analysis["region_input"], analysis["region_sha256"])
    with codelength_path.open(newline="", encoding="utf-8") as handle:
        codelength_input = list(csv.DictReader(handle))
    codelength_rows = []
    objective_names = {"cloud-aware": "clear-weighted", "cloud-agnostic": "cloud-agnostic"}
    for objective, method in objective_names.items():
        selected = [
            row
            for row in codelength_input
            if row["objective"] == objective and int(row["rate_weight"]) == 300
        ]
        if {int(row["seed"]) for row in selected} != {42, 43, 44, 45} or len(selected) != 4:
            raise ValueError(f"incomplete conditional-codelength cells: {objective}")
        mean, ci95 = _summary([float(row["clear_to_cloud_ratio"]) for row in selected])
        codelength_rows.append(
            {
                "method": method,
                "rate_weight": 300,
                "clear_to_cloud_ratio": mean,
                "ci95": ci95,
                "n_seeds": 4,
            }
        )

    region_payload = json.loads(region_path.read_text(encoding="utf-8"))
    region_rows = []
    arm_names = {"Sep-frozen": "clear-weighted", "Vanilla": "cloud-agnostic"}
    for arm, method in arm_names.items():
        for region in ("gt", "dil1", "dil2", "omcm"):
            record = region_payload["bd_rate_vs_elic"][arm][region]
            per_seed = record["per_seed"]
            if set(per_seed) != {"42", "43", "44", "45"}:
                raise ValueError(f"incomplete region-sensitivity cells: {arm}, {region}")
            mean, ci95 = _summary([float(per_seed[str(seed)]) for seed in (42, 43, 44, 45)])
            if not math.isclose(mean, float(record["mean"]), rel_tol=0.0, abs_tol=1.0e-12) or not math.isclose(
                ci95, float(record["ci"]), rel_tol=0.0, abs_tol=2.0e-12
            ):
                raise ValueError(f"region-sensitivity aggregate differs: {arm}, {region}")
            region_rows.append(
                {
                    "method": method,
                    "region": region,
                    "byte_change_pct": float(record["mean"]),
                    "ci95_pct": float(record["ci"]),
                    "n_seeds": 4,
                }
            )

    codelength_output = _root(config, analysis["codelength_output"])
    region_output = _root(config, analysis["region_output"])
    _write(codelength_output, codelength_rows)
    _write(region_output, region_rows)
    return {"codelength_output": str(codelength_output), "region_output": str(region_output)}
