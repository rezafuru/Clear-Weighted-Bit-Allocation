import csv
import json
import math
from copy import deepcopy
from pathlib import Path
from typing import Any

from clear_weighted_codec.codec import build_codec, encoded_bits
from clear_weighted_codec.config import load_config
from clear_weighted_codec.data import AllClearDataset
from clear_weighted_codec.results import mean_finite


def _root(config: dict[str, Any], value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else Path(config["_project_root"]) / path


def _device(value: str) -> str:
    import torch

    if value != "auto":
        return value
    return "cuda" if torch.cuda.is_available() else "cpu"


def refit_entropy_quantiles(
    model: Any,
    max_steps: int = 20000,
    learning_rate: float = 5.0e-2,
    tolerance: float = 1.0e-4,
    check_every: int = 500,
    patience: int = 4,
) -> float | None:
    import torch

    parameters = [parameter for name, parameter in model.named_parameters() if name.endswith("quantiles")]
    if not parameters:
        return None
    with torch.no_grad():
        best = float(model.aux_loss().detach())
        best_state = [parameter.detach().clone() for parameter in parameters]
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)
    stale = 0
    with torch.enable_grad():
        for step in range(1, max_steps + 1):
            optimizer.zero_grad(set_to_none=True)
            loss = model.aux_loss()
            loss.backward()
            optimizer.step()
            if step % check_every != 0:
                continue
            with torch.no_grad():
                value = float(model.aux_loss().detach())
            if value < best - tolerance * max(abs(best), 1.0):
                best = value
                best_state = [parameter.detach().clone() for parameter in parameters]
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break
    with torch.no_grad():
        for parameter, snapshot in zip(parameters, best_state):
            parameter.copy_(snapshot)
    return best


def prepare_entropy(model: Any) -> float | None:
    from clear_weighted_codec.entropy import prepare_entropy_backend

    auxiliary_loss = None
    if not bool(getattr(model, "_aux_loss_tuned", False)):
        auxiliary_loss = refit_entropy_quantiles(model)
    model.update(force=True)
    prepare_entropy_backend(model)
    return auxiliary_loss


def _psnr(error: float, count: float) -> float:
    if count <= 0:
        return math.nan
    mse = error / count
    return math.inf if mse == 0 else -10.0 * math.log10(mse)


def evaluate(config: dict[str, Any]) -> dict[str, Any]:
    import torch

    checkpoint = config["model"].get("checkpoint")
    if not checkpoint:
        raise ValueError("model.checkpoint is required for real-byte evaluation")
    device = _device(config["runtime"]["device"])
    model: Any = build_codec(config).to(device).eval()
    auxiliary_loss = prepare_entropy(model)
    data = config["data"]
    evaluation = config["evaluation"]
    dataset: Any = AllClearDataset(
        root=_root(config, data["root"]),
        split=evaluation["split"],
        image_size=int(data["image_size"]),
        crop=data["eval_crop"],
        rgb_bands=tuple(data["rgb_bands"]),
        detector_bands=tuple(data["detector_bands"]),
        cloud_mask_band=int(data["cloud_mask_band"]),
        reflectance_scale=float(data["reflectance_scale"]),
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=int(evaluation["batch_size"]),
        shuffle=False,
        num_workers=int(config["runtime"]["workers"]),
    )
    rows = []
    totals = {
        "bits": 0.0,
        "pixels": 0.0,
        "error_all": 0.0,
        "count_all": 0.0,
        "error_clear": 0.0,
        "count_clear": 0.0,
        "error_cloud": 0.0,
        "count_cloud": 0.0,
    }
    with torch.no_grad():
        for batch in loader:
            rgb = batch["rgb"].to(device)
            compressed = model.compress(rgb)
            reconstruction = model.decompress(compressed["strings"], compressed["shape"])["x_hat"].clamp(0.0, 1.0)
            bits = encoded_bits(compressed["strings"])
            squared = torch.square(reconstruction - rgb)
            clear = batch["clear"].to(device)
            cloud = batch["cloud"].to(device)
            for index, bit_count in enumerate(bits):
                all_error = float(squared[index].sum())
                clear_error = float((squared[index] * clear[index]).sum())
                cloud_error = float((squared[index] * cloud[index]).sum())
                pixels = int(rgb.shape[-2] * rgb.shape[-1])
                all_count = int(squared[index].numel())
                clear_count = float(clear[index].sum()) * rgb.shape[1]
                cloud_count = float(cloud[index].sum()) * rgb.shape[1]
                rows.append(
                    {
                        "image_id": batch["path"][index],
                        "bytes": bit_count // 8,
                        "bpp_real": bit_count / pixels,
                        "clear_fraction": float(clear[index].mean()),
                        "cloud_fraction": float(cloud[index].mean()),
                        "psnr_clear_db": _psnr(clear_error, clear_count),
                        "psnr_cloud_db": _psnr(cloud_error, cloud_count),
                        "psnr_all_db": _psnr(all_error, all_count),
                    }
                )
                totals["bits"] += bit_count
                totals["pixels"] += pixels
                totals["error_all"] += all_error
                totals["count_all"] += all_count
                totals["error_clear"] += clear_error
                totals["count_clear"] += clear_count
                totals["error_cloud"] += cloud_error
                totals["count_cloud"] += cloud_count
    output = _root(config, evaluation["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    mean_bpp, bpp_count = mean_finite(rows, "bpp_real")
    mean_clear, clear_count = mean_finite(rows, "psnr_clear_db")
    mean_cloud, cloud_count = mean_finite(rows, "psnr_cloud_db")
    mean_all, all_count = mean_finite(rows, "psnr_all_db")
    summary = {
        "split": evaluation["split"],
        "images": len(rows),
        "bpp_real": mean_bpp,
        "bpp_real_images": bpp_count,
        "psnr_clear_db": mean_clear,
        "psnr_clear_images": clear_count,
        "psnr_cloud_db": mean_cloud,
        "psnr_cloud_images": cloud_count,
        "psnr_all_db": mean_all,
        "psnr_all_images": all_count,
        "auxiliary_loss_after_refit": auxiliary_loss,
        "real_bytes": True,
    }
    output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def evaluate_sweep(config: dict[str, Any]) -> dict[str, Any]:
    sweep = config["sweep"]
    output_root = _root(config, sweep["output_root"])
    cells = []
    for arm_name, arm in sweep["arms"].items():
        training_config = load_config(_root(config, arm["config"]))
        for seed in arm.get("seeds", sweep["seeds"]):
            for rate in arm["rate_weights"]:
                checkpoint = _root(
                    config,
                    f"{arm['run_directory']}/rd{rate}/seed{seed}/codec_best.pt",
                )
                if not checkpoint.is_file():
                    raise FileNotFoundError(f"evaluation checkpoint is absent: {checkpoint}")
                cell = deepcopy(training_config)
                cell["runtime"]["device"] = config["runtime"]["device"]
                cell["runtime"]["workers"] = config["runtime"]["workers"]
                cell["model"]["checkpoint"] = str(checkpoint)
                cell["evaluation"] = deepcopy(config["evaluation"])
                output = output_root / arm_name / f"rd{rate}" / f"seed{seed}.csv"
                cell["evaluation"]["output"] = str(output)
                result = evaluate(cell)
                cells.append(
                    {
                        "arm": arm_name,
                        "rate_weight": rate,
                        "seed": seed,
                        "summary": str(output.with_suffix(".summary.json")),
                        **result,
                    }
                )
    return {"cells": len(cells), "output_root": str(output_root), "results": cells}
