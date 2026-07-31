import csv
import hashlib
import json
import math
import random
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from clear_weighted_codec.config import load_config
from clear_weighted_codec.network_evaluation import IMAGE_PIXELS, _finite, _root, _tilt_weights
from clear_weighted_codec.scheduling import Payload, ScheduleTrace

CODEC_SEEDS = (42, 43, 44, 45)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _registered_path(config: dict[str, Any], entry: Mapping[str, Any], label: str) -> tuple[Path, str]:
    path_value = entry.get("path")
    expected = entry.get("sha256")
    if not path_value or not expected:
        raise ValueError(f"network_grid.traces.{label} requires path and sha256")
    path = _root(config, str(path_value))
    actual = _sha256(path)
    if actual != expected:
        raise ValueError(f"registered trace digest differs for {label}")
    return path, actual


def _validate_protocol(config: dict[str, Any]) -> None:
    protocol = config["protocol"]
    grid = config["network_grid"]
    if (
        int(protocol["arrivals_per_contact"]) != 300
        or float(protocol["target_mean_cloud_fraction"]) != 0.9
        or int(protocol["layer_header_bytes"]) != 16
        or int(protocol["base_deadline_contacts"]) != 1
        or int(protocol["full_deadline_contacts"]) != 3
        or int(protocol["storage_capture_volumes"]) != 3
        or protocol["packet_resumption"] != "byte_offset"
        or int(grid["expected_valprop_rows"]) != 501
        or int(grid["expected_test_rows"]) != 4052
    ):
        raise ValueError("network protocol differs from the registered experiment")


def _read_rows(path: Path, expected_rows: int, label: str) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    required = {
        "image_id",
        "base_bytes",
        "refinement_bytes",
        "full_bytes",
        "native_value",
        "clear_pixels",
        "base_clear_psnr_db",
        "full_clear_psnr_db",
    }
    if len(rows) != expected_rows or not rows or not required <= set(rows[0]):
        raise ValueError(f"{label} must contain {expected_rows} progressive rows")
    for row in rows:
        row["image_id"] = _canonical_image_id(row["image_id"])
    paths = [row["image_id"] for row in rows]
    if len(set(paths)) != len(paths):
        raise ValueError(f"{label} contains duplicate image paths")
    for row in rows:
        try:
            base = int(row["base_bytes"])
            refinement = int(row["refinement_bytes"])
            full = int(row["full_bytes"])
        except (TypeError, ValueError) as error:
            raise ValueError(f"{label} contains non-integer byte counts") from error
        if base < 0 or refinement < 0 or full != base + refinement:
            raise ValueError(f"{label} progressive byte accounting differs")
        native = _finite(row, "native_value")
        clear = _finite(row, "clear_pixels")
        if native < 0.0 or not 0.0 <= clear <= IMAGE_PIXELS:
            raise ValueError(f"{label} contains an invalid value signal")
        for field in ("base_clear_psnr_db", "full_clear_psnr_db"):
            try:
                psnr = float(row[field])
            except (TypeError, ValueError) as error:
                raise ValueError(f"{label} contains invalid {field}") from error
            if clear > 0.0 and not math.isfinite(psnr):
                raise ValueError(f"{label} requires finite clear-region PSNR for nonempty clear support")
    return rows


def _canonical_image_id(value: str) -> str:
    path = Path(value).as_posix()
    prefix = "data/allclear/"
    return path[len(prefix) :] if path.startswith(prefix) else path


def _canonical_roi_id(image_id: str) -> str:
    candidates = set()
    for part in Path(image_id).parts:
        for token in part.replace(".", "_").split("_"):
            suffix = token[3:]
            if token.startswith("roi") and suffix and suffix.isascii() and suffix.isdecimal():
                candidates.add(token)
    if not candidates:
        raise ValueError(f"image path contains no canonical AllClear ROI identifier: {image_id}")
    if len(candidates) != 1:
        raise ValueError(f"canonical AllClear ROI identifiers disagree: {image_id}")
    return next(iter(candidates))


def _read_detector(path: Path, expected_rows: int, expected_paths: Sequence[str]) -> dict[str, float]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != expected_rows or not rows:
        raise ValueError("common detector trace must align with the test population")
    paths = [_canonical_image_id(row.get("image_id") or row.get("path") or "") for row in rows]
    if paths != list(expected_paths) or len(set(paths)) != len(paths):
        raise ValueError("common detector ordered image paths differ from progressive traces")
    detector = {}
    for path_value, row in zip(paths, rows, strict=True):
        if row.get("common_value") not in (None, ""):
            value = _finite(row, "common_value")
        elif row.get("predicted_clear_pixels") not in (None, ""):
            value = _finite(row, "predicted_clear_pixels")
        elif row.get("predicted_clear_fraction") not in (None, ""):
            value = IMAGE_PIXELS * _finite(row, "predicted_clear_fraction")
        elif row.get("cloud_frac_pred_soft") not in (None, ""):
            value = IMAGE_PIXELS * (1.0 - _finite(row, "cloud_frac_pred_soft"))
        else:
            raise ValueError("common detector trace contains no supported score")
        if not 0.0 <= value <= IMAGE_PIXELS:
            raise ValueError("common detector values lie outside the image")
        detector[path_value] = value
    return detector


def _quality_gates(inputs: Mapping[int, Mapping[str, Sequence[Mapping[str, str]]]]) -> dict[str, Any]:
    output = {}
    for split, threshold in (("valprop", 0.15), ("test", 0.20)):
        reference = inputs[CODEC_SEEDS[0]][f"ca_{split}"]
        reference_paths = [row["image_id"] for row in reference]
        reference_clear = [_finite(dict(row), "clear_pixels") for row in reference]
        eligibility = {
            field: [row["image_id"] for row in reference if math.isfinite(float(row[field]))]
            for field in ("base_clear_psnr_db", "full_clear_psnr_db")
        }
        seed_rows = []
        for seed in CODEC_SEEDS:
            ca_rows = inputs[seed][f"ca_{split}"]
            cw_rows = inputs[seed][f"cw_{split}"]
            for label, rows in (("CA", ca_rows), ("CW", cw_rows)):
                if [row["image_id"] for row in rows] != reference_paths:
                    raise ValueError(f"{split} ordered paths differ for {label} seed {seed}")
                if any(
                    not math.isclose(left, _finite(dict(row), "clear_pixels"), rel_tol=0.0, abs_tol=1.0e-6)
                    for left, row in zip(reference_clear, rows, strict=True)
                ):
                    raise ValueError(f"{split} clear pixels differ for {label} seed {seed}")
                for field, expected_paths in eligibility.items():
                    actual_paths = [row["image_id"] for row in rows if math.isfinite(float(row[field]))]
                    if actual_paths != expected_paths:
                        raise ValueError(f"{split} eligible {field} paths differ for {label} seed {seed}")
            eligible = eligibility["full_clear_psnr_db"]
            if not eligible:
                raise ValueError(f"{split} has no eligible full-clear PSNR rows")
            eligible_set = set(eligible)
            ca_psnr = statistics.fmean(
                float(row["full_clear_psnr_db"]) for row in ca_rows if row["image_id"] in eligible_set
            )
            cw_psnr = statistics.fmean(
                float(row["full_clear_psnr_db"]) for row in cw_rows if row["image_id"] in eligible_set
            )
            gap = cw_psnr - ca_psnr
            if split == "test" and abs(gap) > 0.50:
                raise ValueError(f"test paired seed {seed} full-clear PSNR gap exceeds 0.50 dB")
            seed_rows.append(
                {
                    "codec_seed": seed,
                    "ca_full_clear_psnr_db": ca_psnr,
                    "cw_full_clear_psnr_db": cw_psnr,
                    "cw_minus_ca_db": gap,
                    "absolute_gap_db": abs(gap),
                    "eligible_full_clear_psnr_rows": len(eligible),
                    "ca_full_progressive_wire_bytes": sum(int(row["full_bytes"]) for row in ca_rows),
                    "cw_full_progressive_wire_bytes": sum(int(row["full_bytes"]) for row in cw_rows),
                }
            )
        four_seed_gap = abs(
            statistics.fmean(row["cw_full_clear_psnr_db"] for row in seed_rows)
            - statistics.fmean(row["ca_full_clear_psnr_db"] for row in seed_rows)
        )
        if four_seed_gap > threshold:
            raise ValueError(f"{split} four-seed full-clear PSNR gap exceeds {threshold:.2f} dB")
        ca_wire = sum(int(row["ca_full_progressive_wire_bytes"]) for row in seed_rows)
        cw_wire = sum(int(row["cw_full_progressive_wire_bytes"]) for row in seed_rows)
        if split == "valprop" and cw_wire >= ca_wire:
            raise ValueError("validation CW full progressive bytes must be lower than CA bytes")
        output["validation" if split == "valprop" else split] = {
            "threshold_db": threshold,
            "four_seed_absolute_gap_db": four_seed_gap,
            "pooled_ca_full_progressive_wire_bytes": ca_wire,
            "pooled_cw_full_progressive_wire_bytes": cw_wire,
            "pooled_cw_wire_byte_saving": ca_wire - cw_wire,
            "per_seed": seed_rows,
        }
    return output


def _quality_rows(quality: Mapping[str, Any]) -> list[dict[str, Any]]:
    output = []
    for split in ("validation", "test"):
        record = quality[split]
        per_seed = record["per_seed"]
        ca_wire = int(record["pooled_ca_full_progressive_wire_bytes"])
        cw_wire = int(record["pooled_cw_full_progressive_wire_bytes"])
        output.append(
            {
                "split": split,
                "ca_mean_full_clear_psnr_db": statistics.fmean(row["ca_full_clear_psnr_db"] for row in per_seed),
                "cw_mean_full_clear_psnr_db": statistics.fmean(row["cw_full_clear_psnr_db"] for row in per_seed),
                "four_seed_absolute_gap_db": record["four_seed_absolute_gap_db"],
                "four_seed_threshold_db": record["threshold_db"],
                "maximum_seed_absolute_gap_db": max(row["absolute_gap_db"] for row in per_seed),
                "paired_seed_threshold_db": 0.50 if split == "test" else "",
                "eligible_rows_per_seed": per_seed[0]["eligible_full_clear_psnr_rows"],
                "pooled_ca_full_progressive_wire_bytes": ca_wire,
                "pooled_cw_full_progressive_wire_bytes": cw_wire,
                "pooled_cw_wire_byte_saving": ca_wire - cw_wire,
                "pooled_cw_wire_byte_saving_pct": 100.0 * (ca_wire - cw_wire) / ca_wire,
            }
        )
    return output


def _trace_entry(traces: Mapping[Any, Any], seed: int, name: str) -> Mapping[str, Any]:
    try:
        seed_entry = traces[seed] if seed in traces else traces[str(seed)]
        entry = seed_entry[name]
    except (KeyError, TypeError) as error:
        raise ValueError(f"network_grid.traces.{seed}.{name} is required") from error
    if not isinstance(entry, Mapping):
        raise ValueError(f"network_grid.traces.{seed}.{name} must be a mapping")
    return entry


def _validate_trace_summary(
    summary: Mapping[str, Any],
    trace_sha256: str,
    seed: int,
    objective: str,
    split: str,
    expected_rows: int,
    codec_sha256: str,
    readout_sha256: str,
) -> None:
    objective_name, rate_weight = ("clear_weighted_mse", 10000.0) if objective == "cw" else ("uniform_mse", 4567.0)
    expected = {
        "split": split,
        "images": expected_rows,
        "layer_header_bytes": 16,
        "stream_order": ["anchor", "non_anchor", "hyperlatent"],
        "base_layer": ["hyperlatent", "anchor"],
        "refinement_layer": ["non_anchor"],
        "hook_bitstream_identity": True,
        "trace_sha256": trace_sha256,
        "codec_seed": seed,
        "codec_objective": objective_name,
        "codec_rate_weight": rate_weight,
        "codec_checkpoint_sha256": codec_sha256,
        "reported_codec_sha256": codec_sha256,
        "expected_readout_sha256": readout_sha256,
    }
    if any(summary.get(key) != value for key, value in expected.items()):
        raise ValueError(f"{objective} {split} progressive trace provenance differs from the paper")
    readout_format = summary.get("readout_format_version")
    readout_file = summary.get("readout_checkpoint_sha256")
    readout_state = summary.get("readout_state_sha256")
    matches_reported = readout_file == readout_sha256
    if (
        readout_format not in (0, 1)
        or not isinstance(readout_file, str)
        or len(readout_file) != 64
        or not isinstance(readout_state, str)
        or len(readout_state) != 64
        or summary.get("readout_matches_reported") is not matches_reported
        or summary.get("reported_readout_sha256") != (readout_sha256 if matches_reported else None)
        or (readout_format == 0 and not matches_reported)
    ):
        raise ValueError(f"{objective} {split} readout provenance differs from the paper")


def _registered_progressive_trace(
    config: dict[str, Any],
    entry: Mapping[str, Any],
    label: str,
    seed: int,
    objective: str,
    split: str,
    expected_rows: int,
    codec_sha256: str,
    readout_sha256: str,
) -> tuple[Path, str, str, bool]:
    path, trace_sha256 = _registered_path(config, entry, label)
    summary_entry = {"path": entry.get("summary_path"), "sha256": entry.get("summary_sha256")}
    summary_path, summary_sha256 = _registered_path(config, summary_entry, f"{label}.summary")
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} progressive trace summary is invalid") from error
    if not isinstance(summary, Mapping):
        raise ValueError(f"{label} progressive trace summary must be a mapping")
    _validate_trace_summary(
        summary,
        trace_sha256,
        seed,
        objective,
        split,
        expected_rows,
        codec_sha256,
        readout_sha256,
    )
    return path, trace_sha256, summary_sha256, bool(summary["readout_matches_reported"])


def _load_inputs(config: dict[str, Any]) -> tuple[dict[int, dict[str, list[dict[str, str]]]], dict[str, Any]]:
    grid = config["network_grid"]
    traces = grid["traces"]
    valprop_rows = int(grid["expected_valprop_rows"])
    test_rows = int(grid["expected_test_rows"])
    loaded: dict[int, dict[str, list[dict[str, str]]]] = {}
    digests: dict[str, str] = {}
    reported_readouts: dict[str, bool] = {}
    external = load_config(Path(config["_project_root"]) / "manifests" / "external_assets.yaml")
    checkpoint_manifest = external["network_checkpoints"]
    if checkpoint_manifest["hash_algorithm"] != "sha256":
        raise ValueError("network checkpoint identity must use SHA-256")
    for seed in CODEC_SEEDS:
        loaded[seed] = {}
        for name, count in (
            ("ca_valprop", valprop_rows),
            ("cw_valprop", valprop_rows),
            ("ca_test", test_rows),
            ("cw_test", test_rows),
        ):
            label = f"{seed}.{name}"
            objective, split = name.split("_", 1)
            codec_group = "clear_weighted_rd10000" if objective == "cw" else "cloud_agnostic_rd4567"
            readout_group = "clear_weighted_readout" if objective == "cw" else "cloud_agnostic_readout"
            codec_sha256 = str(checkpoint_manifest[codec_group][f"seed{seed}"])
            readout_sha256 = str(checkpoint_manifest[readout_group][f"seed{seed}"])
            path, digest, summary_digest, matches_reported = _registered_progressive_trace(
                config,
                _trace_entry(traces, seed, name),
                label,
                seed,
                objective,
                split,
                count,
                codec_sha256,
                readout_sha256,
            )
            loaded[seed][name] = _read_rows(path, count, label)
            digests[label] = digest
            digests[f"{label}.summary"] = summary_digest
            reported_readouts[label] = matches_reported
    for split in ("valprop", "test"):
        canonical = loaded[CODEC_SEEDS[0]][f"ca_{split}"]
        paths = [row["image_id"] for row in canonical]
        clear = [_finite(row, "clear_pixels") for row in canonical]
        for seed in CODEC_SEEDS:
            for objective in ("ca", "cw"):
                rows = loaded[seed][f"{objective}_{split}"]
                if [row["image_id"] for row in rows] != paths:
                    raise ValueError(f"ordered {split} image paths differ across traces")
                if any(
                    not math.isclose(left, _finite(row, "clear_pixels"), rel_tol=0.0, abs_tol=1.0e-6)
                    for left, row in zip(clear, rows, strict=True)
                ):
                    raise ValueError(f"{split} clear pixels differ across traces")
    validation_paths = {row["image_id"] for row in loaded[CODEC_SEEDS[0]]["ca_valprop"]}
    test_paths_set = {row["image_id"] for row in loaded[CODEC_SEEDS[0]]["ca_test"]}
    if any(Path(path).parts[0] != "valprop" for path in validation_paths):
        raise ValueError("validation image paths must use the valprop split prefix")
    if any(Path(path).parts[0] != "test" for path in test_paths_set):
        raise ValueError("test image paths must use the test split prefix")
    if validation_paths & test_paths_set:
        raise ValueError("validation and test progressive populations overlap")
    validation_rois = {_canonical_roi_id(path) for path in validation_paths}
    test_rois = {_canonical_roi_id(path) for path in test_paths_set}
    if validation_rois & test_rois:
        raise ValueError("validation and test AllClear ROI populations overlap")
    quality = _quality_gates(loaded)
    detector_path, detector_digest = _registered_path(config, grid["common_detector"], "common_detector")
    if detector_digest != external["network_evidence"]["common_detector_test_sha256"]:
        raise ValueError("common detector identity differs from the paper")
    test_paths = [row["image_id"] for row in loaded[CODEC_SEEDS[0]]["ca_test"]]
    detector = _read_detector(detector_path, test_rows, test_paths)
    digests["common_detector"] = detector_digest
    path_digests = {
        split: _canonical_sha256([row["image_id"] for row in loaded[CODEC_SEEDS[0]][f"ca_{split}"]])
        for split in ("valprop", "test")
    }
    return loaded, {
        "digests": digests,
        "detector": detector,
        "path_digests": path_digests,
        "quality": quality,
        "reported_readouts": reported_readouts,
        "all_readouts_match_reported": all(reported_readouts.values()),
    }


def _capture_volume(rows: Sequence[dict[str, str]], arrivals_per_contact: int, target: float) -> tuple[int, float]:
    clouds = [1.0 - _finite(row, "clear_pixels") / IMAGE_PIXELS for row in rows]
    weights = _tilt_weights(clouds, target)
    achieved = sum(weight * cloud for weight, cloud in zip(weights, clouds, strict=True))
    if not math.isclose(achieved, target, rel_tol=0.0, abs_tol=1.0e-9):
        raise ValueError("cloud tilt did not reach the registered target")
    weighted_mean = sum(weight * int(row["full_bytes"]) for weight, row in zip(weights, rows, strict=True))
    return math.floor(arrivals_per_contact * weighted_mean), achieved


def _sample(rows: Sequence[dict[str, str]], contacts: int, arrivals: int, seed: int, target: float) -> list[int]:
    clouds = [1.0 - _finite(row, "clear_pixels") / IMAGE_PIXELS for row in rows]
    weights = _tilt_weights(clouds, target)
    return random.Random(seed).choices(range(len(rows)), weights=weights, k=contacts * arrivals)


def _payloads_from_rows(
    rows: Sequence[dict[str, str]],
    sampled: Sequence[int],
    arrivals: int,
    signal: str,
    detector: Mapping[str, float],
    header_bytes: int,
) -> tuple[list[Payload], dict[int, dict[str, str]]]:
    payloads = []
    evaluator = {}
    for item_id, source_index in enumerate(sampled):
        row = rows[source_index]
        if signal == "native":
            value = _finite(row, "native_value")
        elif signal == "common":
            value = detector[row["image_id"]]
        elif signal == "uniform":
            value = 1.0
        else:
            raise ValueError(f"unknown queue signal: {signal}")
        payloads.append(
            Payload(
                item_id=item_id,
                arrival_contact=item_id // arrivals,
                base_bytes=int(row["base_bytes"]),
                refinement_bytes=int(row["refinement_bytes"]),
                native_value=value,
            )
        )
        evaluator[item_id] = row
    if header_bytes <= 0:
        raise ValueError("layer header bytes must be positive")
    return payloads, evaluator


def _stable_floor(value: float) -> int:
    nearest = round(value)
    return nearest if abs(value - nearest) <= 1.0e-9 else math.floor(value)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError("cannot write an empty result table")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _normalize_full_contacts(trace: ScheduleTrace, payloads: Sequence[Payload]) -> ScheduleTrace:
    full = dict(trace.full_contact_by_item)
    for payload in payloads:
        if payload.refinement_bytes == 0 and payload.item_id in trace.base_contact_by_item:
            full[payload.item_id] = trace.base_contact_by_item[payload.item_id]
    if full == trace.full_contact_by_item:
        return trace
    return ScheduleTrace(
        contacts=trace.contacts,
        base_contact_by_item=trace.base_contact_by_item,
        full_contact_by_item=full,
        evicted_base_items=trace.evicted_base_items,
        evicted_refinement_items=trace.evicted_refinement_items,
        storage_high_water_bytes=trace.storage_high_water_bytes,
    )
