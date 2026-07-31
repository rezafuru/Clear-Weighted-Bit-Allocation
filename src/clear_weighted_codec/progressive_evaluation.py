import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any

from clear_weighted_codec.checkpoints import file_digest
from clear_weighted_codec.codec import build_codec
from clear_weighted_codec.config import load_config
from clear_weighted_codec.data import AllClearDataset, valprop_indexes
from clear_weighted_codec.evaluation import prepare_entropy
from clear_weighted_codec.progressive import (
    LAYER_HEADER_BYTES,
    capture_side_parameters,
    decode_base,
    predicted_clear_pixels,
    progressive_byte_counts,
    stream_byte_counts,
)
from clear_weighted_codec.readout import load_readout, readout_identity


def _root(config: dict[str, Any], value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else Path(config["_project_root"]) / path


def _device(value: str) -> str:
    import torch

    if value != "auto":
        return value
    return "cuda" if torch.cuda.is_available() else "cpu"


def _psnr(error: float, count: float) -> float:
    if count <= 0.0:
        return math.nan
    mse = error / count
    return math.inf if mse == 0.0 else -10.0 * math.log10(mse)


def _reported_checkpoints(config: dict[str, Any]) -> tuple[str, str]:
    objective = str(config["loss"]["objective"])
    rate_weight = float(config["loss"]["rate_weight"])
    if objective == "clear_weighted_mse" and rate_weight == 10000.0:
        codec_group = "clear_weighted_rd10000"
        readout_group = "clear_weighted_readout"
    elif objective == "uniform_mse" and rate_weight == 4567.0:
        codec_group = "cloud_agnostic_rd4567"
        readout_group = "cloud_agnostic_readout"
    else:
        raise ValueError("progressive evaluation requires a selected network operating point")
    seed = f"seed{int(config['runtime']['seed'])}"
    manifest = load_config(Path(config["_project_root"]) / "manifests" / "external_assets.yaml")
    checkpoints = manifest["network_checkpoints"]
    try:
        return str(checkpoints[codec_group][seed]), str(checkpoints[readout_group][seed])
    except KeyError as error:
        raise ValueError("selected network checkpoint is absent from the release manifest") from error


def evaluate_progressive(config: dict[str, Any]) -> dict[str, Any]:
    import torch

    if not config["model"].get("checkpoint"):
        raise ValueError("model.checkpoint is required for progressive evaluation")
    evaluation = config["progressive_evaluation"]
    device = _device(config["runtime"]["device"])
    codec: Any = build_codec(config).to(device).eval()
    prepare_entropy(codec)
    codec_checkpoint = _root(config, config["model"]["checkpoint"])
    codec_checkpoint_sha256 = file_digest(codec_checkpoint)
    reported_codec_sha256, reported_readout_sha256 = _reported_checkpoints(config)
    readout_checkpoint = _root(config, evaluation["readout_checkpoint"])
    head = load_readout(
        readout_checkpoint,
        device,
        {
            "codec_checkpoint_sha256": codec_checkpoint_sha256,
            "codec_seed": int(config["runtime"]["seed"]),
            "codec_objective": str(config["loss"]["objective"]),
            "codec_rate_weight": float(config["loss"]["rate_weight"]),
            "readout_seed": 10_000 + int(config["runtime"]["seed"]),
            "reported_codec_sha256": reported_codec_sha256,
            "reported_readout_sha256": reported_readout_sha256,
        },
    )
    data = config["data"]
    split = str(evaluation["split"])
    source_split = "val" if split == "valprop" else split
    dataset: Any = AllClearDataset(
        root=_root(config, data["root"]),
        split=source_split,
        image_size=int(data["image_size"]),
        crop=data["eval_crop"],
        rgb_bands=tuple(data["rgb_bands"]),
        detector_bands=tuple(data["detector_bands"]),
        cloud_mask_band=int(data["cloud_mask_band"]),
        reflectance_scale=float(data["reflectance_scale"]),
    )
    if split == "valprop":
        dataset = torch.utils.data.Subset(dataset, valprop_indexes(dataset, data["valprop"]))
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=int(evaluation["batch_size"]),
        shuffle=False,
        num_workers=int(config["runtime"]["workers"]),
    )
    rows: list[dict[str, Any]] = []
    bitstream_identity = False
    with torch.no_grad():
        for batch in loader:
            rgb = batch["rgb"].to(device)
            if not rows:
                without_hook = codec.compress(rgb)
            side_parameters, compressed = capture_side_parameters(codec, rgb)
            if not rows:
                if without_hook["strings"] != compressed["strings"]:
                    raise RuntimeError("readout hook changes the progressive bitstream")
                bitstream_identity = True
            stream_counts = stream_byte_counts(compressed["strings"], len(rgb))
            wire_counts = progressive_byte_counts(
                compressed["strings"],
                len(rgb),
                int(evaluation["layer_header_bytes"]),
            )
            base = decode_base(codec, compressed["strings"], compressed["shape"])
            full = codec.decompress(compressed["strings"], compressed["shape"])["x_hat"].clamp(0.0, 1.0)
            native_values = predicted_clear_pixels(head(side_parameters)).cpu()
            clear = batch["clear"].to(device)
            cloud = batch["cloud"].to(device)
            base_error = (base - rgb).square()
            full_error = (full - rgb).square()
            for index, ((anchor, non_anchor, hyperlatent), (base_wire, refinement_wire)) in enumerate(
                zip(stream_counts, wire_counts, strict=True)
            ):
                clear_count = float(clear[index].sum()) * rgb.shape[1]
                image_id = Path(batch["path"][index])
                if split == "valprop":
                    image_id = Path("valprop", *image_id.parts[1:])
                rows.append(
                    {
                        "image_id": image_id.as_posix(),
                        "anchor_bytes": anchor,
                        "non_anchor_bytes": non_anchor,
                        "hyperlatent_bytes": hyperlatent,
                        "base_payload_bytes": anchor + hyperlatent,
                        "refinement_payload_bytes": non_anchor,
                        "base_bytes": base_wire,
                        "refinement_bytes": refinement_wire,
                        "full_bytes": base_wire + refinement_wire,
                        "native_value": float(native_values[index]),
                        "clear_pixels": float(clear[index].sum()),
                        "cloud_fraction": float(cloud[index].mean()),
                        "base_clear_psnr_db": _psnr(float((base_error[index] * clear[index]).sum()), clear_count),
                        "full_clear_psnr_db": _psnr(float((full_error[index] * clear[index]).sum()), clear_count),
                    }
                )
    output = _root(config, evaluation["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    base_psnr = [float(row["base_clear_psnr_db"]) for row in rows if math.isfinite(float(row["base_clear_psnr_db"]))]
    full_psnr = [float(row["full_clear_psnr_db"]) for row in rows if math.isfinite(float(row["full_clear_psnr_db"]))]
    readout_format_version, readout_state_sha256 = readout_identity(readout_checkpoint)
    readout_checkpoint_sha256 = file_digest(readout_checkpoint)
    readout_matches_reported = readout_checkpoint_sha256 == reported_readout_sha256
    result = {
        "split": evaluation["split"],
        "images": len(rows),
        "layer_header_bytes": int(evaluation["layer_header_bytes"]),
        "stream_order": ["anchor", "non_anchor", "hyperlatent"],
        "base_layer": ["hyperlatent", "anchor"],
        "refinement_layer": ["non_anchor"],
        "hook_bitstream_identity": bitstream_identity,
        "trace_sha256": file_digest(output),
        "codec_seed": int(config["runtime"]["seed"]),
        "codec_objective": str(config["loss"]["objective"]),
        "codec_rate_weight": float(config["loss"]["rate_weight"]),
        "codec_checkpoint_sha256": codec_checkpoint_sha256,
        "readout_checkpoint_sha256": readout_checkpoint_sha256,
        "readout_format_version": readout_format_version,
        "readout_state_sha256": readout_state_sha256,
        "reported_codec_sha256": reported_codec_sha256,
        "expected_readout_sha256": reported_readout_sha256,
        "reported_readout_sha256": reported_readout_sha256 if readout_matches_reported else None,
        "readout_matches_reported": readout_matches_reported,
        "total_progressive_bytes": sum(int(row["full_bytes"]) for row in rows),
        "base_clear_psnr_db": statistics.fmean(base_psnr),
        "full_clear_psnr_db": statistics.fmean(full_psnr),
    }
    if result["layer_header_bytes"] != LAYER_HEADER_BYTES:
        raise ValueError("paper protocol requires a 16-byte header for each layer")
    output.with_suffix(".summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
