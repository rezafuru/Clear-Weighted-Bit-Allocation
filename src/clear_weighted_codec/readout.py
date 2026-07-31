import json
import random
from pathlib import Path
from typing import Any

import numpy as np

from clear_weighted_codec.checkpoints import file_digest
from clear_weighted_codec.codec import build_codec
from clear_weighted_codec.data import AllClearDataset, valprop_indexes
from clear_weighted_codec.evaluation import prepare_entropy
from clear_weighted_codec.progressive import NativeReadout, capture_side_parameters


def _root(config: dict[str, Any], value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else Path(config["_project_root"]) / path


def _device(value: str) -> str:
    import torch

    if value != "auto":
        return value
    return "cuda" if torch.cuda.is_available() else "cpu"


def _dataset(config: dict[str, Any], split: str, count: int | None = None) -> Any:
    import torch

    data = config["data"]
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
    if count is not None and count < len(dataset):
        stride = max(1, len(dataset) // count)
        dataset = torch.utils.data.Subset(dataset, tuple(range(0, len(dataset), stride))[:count])
    return dataset


def _features(codec: Any, loader: Any, device: str) -> tuple[Any, Any]:
    import torch
    import torch.nn.functional as functional

    features = []
    targets = []
    with torch.no_grad():
        for batch in loader:
            side_parameters, _compressed = capture_side_parameters(codec, batch["rgb"].to(device))
            features.append(side_parameters.cpu())
            targets.append(functional.avg_pool2d(batch["cloud"].float(), 16, 16))
    return torch.cat(features), torch.cat(targets)


def _metrics(prediction: Any, target: Any) -> dict[str, float]:
    predicted_cloud = prediction.mean(dim=(1, 2, 3)).cpu().numpy()
    target_cloud = target.mean(dim=(1, 2, 3)).cpu().numpy()
    return {
        "cloud_fraction_mae": float(np.abs(predicted_cloud - target_cloud).mean()),
        "clear_fraction_pearson": float(np.corrcoef(1.0 - predicted_cloud, 1.0 - target_cloud)[0, 1]),
    }


def _state_digest(state: dict[str, Any]) -> str:
    import hashlib

    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def readout_identity(path: Path) -> tuple[int, str]:
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        raise ValueError("readout checkpoint has an unsupported format")
    return int(checkpoint.get("format_version", 0)), _state_digest(checkpoint["state_dict"])


def load_readout(path: Path, device: str, binding: dict[str, Any]) -> NativeReadout:
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    current_format = {
        "format_version",
        "state_dict",
        "state_dict_sha256",
        "input_channels",
        "codec_checkpoint_sha256",
        "codec_seed",
        "codec_objective",
        "codec_rate_weight",
        "readout_seed",
    }
    legacy_format = {"state_dict", "input_channels"}
    checkpoint_keys = frozenset(checkpoint) if isinstance(checkpoint, dict) else frozenset()
    if checkpoint_keys not in {frozenset(current_format), frozenset(legacy_format)}:
        raise ValueError("readout checkpoint has an unsupported format")
    if checkpoint_keys == legacy_format:
        if file_digest(path) != binding["reported_readout_sha256"]:
            raise ValueError("reported readout checkpoint identity differs")
        if binding["codec_checkpoint_sha256"] != binding["reported_codec_sha256"]:
            raise ValueError("reported readout requires its registered codec checkpoint")
    else:
        if checkpoint["format_version"] != 1:
            raise ValueError("readout checkpoint format differs from the paper")
        for key in (
            "codec_checkpoint_sha256",
            "codec_seed",
            "codec_objective",
            "codec_rate_weight",
            "readout_seed",
        ):
            if checkpoint[key] != binding[key]:
                raise ValueError(f"readout {key} differs from the selected codec")
        if _state_digest(checkpoint["state_dict"]) != checkpoint["state_dict_sha256"]:
            raise ValueError("readout state identity is invalid")
    if checkpoint["input_channels"] != 384:
        raise ValueError("readout input width differs from the paper")
    head = NativeReadout(int(checkpoint["input_channels"]))
    head.load_state_dict(checkpoint["state_dict"], strict=True)
    return head.to(device).eval()


def train_readout(config: dict[str, Any]) -> dict[str, Any]:
    import torch

    if not config["model"].get("checkpoint"):
        raise ValueError("model.checkpoint is required for readout training")
    readout = config["readout"]
    seed = 10_000 + int(config["runtime"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    device = _device(config["runtime"]["device"])
    codec: Any = build_codec(config).to(device).eval()
    for parameter in codec.parameters():
        parameter.requires_grad = False
    prepare_entropy(codec)
    batch_size = int(readout["batch_size"])
    workers = int(config["runtime"]["workers"])
    train_dataset = _dataset(config, readout["train_split"], int(readout["train_frames"]))
    validation_dataset = _dataset(
        config,
        readout["validation_split"],
        int(readout["validation_frames"]),
    )
    train_features, train_targets = _features(
        codec,
        torch.utils.data.DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
        ),
        device,
    )
    validation_features, validation_targets = _features(
        codec,
        torch.utils.data.DataLoader(
            validation_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
        ),
        device,
    )
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    head = NativeReadout(int(train_features.shape[1])).to(device)
    optimizer = torch.optim.Adam(head.parameters(), lr=float(readout["learning_rate"]), weight_decay=0.0)
    loss_function = torch.nn.BCEWithLogitsLoss()
    device_features = train_features.to(device)
    device_targets = train_targets.to(device)
    history = []
    for epoch in range(1, int(readout["epochs"]) + 1):
        permutation = torch.randperm(len(device_features), device=device)
        total = 0.0
        head.train()
        for offset in range(0, len(permutation), batch_size):
            indexes = permutation[offset : offset + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(head(device_features[indexes]), device_targets[indexes])
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(indexes)
        history.append({"epoch": epoch, "bce": total / len(device_features)})
    head.eval()
    with torch.no_grad():
        prediction = head(validation_features.to(device)).sigmoid().cpu()
    output = _root(config, readout["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    codec_checkpoint = _root(config, config["model"]["checkpoint"])
    state = head.state_dict()
    checkpoint = {
        "format_version": 1,
        "state_dict": state,
        "state_dict_sha256": _state_digest(state),
        "input_channels": int(train_features.shape[1]),
        "codec_checkpoint_sha256": file_digest(codec_checkpoint),
        "codec_seed": int(config["runtime"]["seed"]),
        "codec_objective": str(config["loss"]["objective"]),
        "codec_rate_weight": float(config["loss"]["rate_weight"]),
        "readout_seed": seed,
    }
    torch.save(checkpoint, output)
    checkpoint_sha256 = file_digest(output)
    result = {
        "checkpoint": str(output),
        "checkpoint_sha256": checkpoint_sha256,
        "parameters": sum(parameter.numel() for parameter in head.parameters()),
        "macs_per_tile": 31_473_664,
        "train_frames": len(train_dataset),
        "validation_frames": len(validation_dataset),
        "codec_checkpoint_sha256": checkpoint["codec_checkpoint_sha256"],
        "codec_seed": checkpoint["codec_seed"],
        "codec_objective": checkpoint["codec_objective"],
        "codec_rate_weight": checkpoint["codec_rate_weight"],
        "readout_seed": seed,
        "state_dict_sha256": checkpoint["state_dict_sha256"],
        "history": history,
        "validation": _metrics(prediction, validation_targets),
    }
    output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
