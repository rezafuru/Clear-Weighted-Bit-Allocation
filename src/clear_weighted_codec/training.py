import json
import random
from pathlib import Path
from typing import Any

import numpy as np

from clear_weighted_codec.codec import build_codec
from clear_weighted_codec.data import AllClearDataset
from clear_weighted_codec.detector import CloudDetector, load_frozen_detector
from clear_weighted_codec.losses import codec_loss


def _device(value: str) -> str:
    import torch

    if value != "auto":
        return value
    return "cuda" if torch.cuda.is_available() else "cpu"


def _root(config: dict[str, Any], value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return Path(config["_project_root"]) / path


def _dataset(config: dict[str, Any], split: str) -> Any:
    data = config["data"]
    crop = data["train_crop"] if split == "train" else data["eval_crop"]
    return AllClearDataset(
        root=_root(config, data["root"]),
        split=split,
        image_size=int(data["image_size"]),
        crop=crop,
        rgb_bands=tuple(data["rgb_bands"]),
        detector_bands=tuple(data["detector_bands"]),
        cloud_mask_band=int(data["cloud_mask_band"]),
        reflectance_scale=float(data["reflectance_scale"]),
    )


def _loader(config: dict[str, Any], split: str) -> Any:
    import torch

    runtime = config["runtime"]
    training = config["training"]
    workers = int(runtime["workers"])
    arguments = {
        "batch_size": int(training["batch_size"]),
        "shuffle": split == "train",
        "num_workers": workers,
        "pin_memory": bool(runtime["pin_memory"]),
        "worker_init_fn": _seed_worker,
    }
    if workers > 0:
        arguments["persistent_workers"] = bool(runtime["persistent_workers"])
        arguments["prefetch_factor"] = int(runtime["prefetch_factor"])
    return torch.utils.data.DataLoader(_dataset(config, split), **arguments)


def _seed_worker(_: int) -> None:
    import torch

    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def _seed(value: int) -> None:
    import torch

    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)


def _configure_backends(runtime: dict[str, Any]) -> None:
    import torch

    if not torch.cuda.is_available():
        return
    torch.backends.cudnn.benchmark = bool(runtime["cudnn_benchmark"])
    torch.set_float32_matmul_precision(str(runtime["matmul_precision"]))


def _output_dir(config: dict[str, Any]) -> Path:
    runtime = config["runtime"]
    rate = config.get("loss", {}).get("rate_weight")
    path = _root(config, runtime["output"]) / f"rd{rate:g}" / f"seed{int(runtime['seed'])}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _save(model: Any, path: Path, config: dict[str, Any], metric: float) -> None:
    import torch

    torch.save(
        {
            "state_dict": model.state_dict(),
            "aux_loss_tuned": False,
            "metric": metric,
            "encoder_size": config["model"].get("encoder_size"),
            "rate_weight": config.get("loss", {}).get("rate_weight"),
            "seed": config["runtime"]["seed"],
        },
        path,
    )


def _autocast(device: str, enabled: bool) -> Any:
    import torch

    device_type = "cuda" if device.startswith("cuda") else "cpu"
    return torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=enabled and device_type == "cuda")


def _should_validate(epoch: int, epochs: int, interval: int) -> bool:
    return epoch == 1 or epoch == epochs or epoch % max(1, interval) == 0


def _scheduler(optimizer: Any, training: dict[str, Any]) -> Any:
    import torch

    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=float(training["scheduler_factor"]),
        patience=int(training["scheduler_patience"]),
        threshold=float(training["scheduler_threshold"]),
        min_lr=float(training["scheduler_min_learning_rate"]),
    )


def _joint_epoch(
    config: dict[str, Any],
    codec: Any,
    detector: Any,
    loader: Any,
    device: str,
    optimizer: Any | None,
    auxiliary_optimizer: Any | None,
) -> dict[str, float]:
    import torch

    if (optimizer is None) != (auxiliary_optimizer is None):
        raise ValueError("main and auxiliary optimizers must be provided together")
    training = optimizer is not None
    codec.train(training)
    detector.train(training)
    criterion = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(float(config["training"]["positive_weight"]), device=device)
    )
    totals = {"total": 0.0, "rd": 0.0, "rate": 0.0, "distortion": 0.0, "mask": 0.0}
    samples = 0
    for batch in loader:
        rgb = batch["rgb"].to(device)
        detector_input = batch["detector"].to(device)
        cloud_target = batch["cloud"].to(device)
        if optimizer is not None and auxiliary_optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            auxiliary_optimizer.zero_grad(set_to_none=True)
        with _autocast(device, bool(config["runtime"]["amp"])):
            cloud_logits = detector(detector_input)
            output = codec(rgb)
            # Paper joint RD300 bootstrap keeps the detector gradient attached.
            losses = codec_loss(
                output["likelihoods"],
                output["x_hat"],
                rgb,
                torch.sigmoid(cloud_logits),
                float(config["loss"]["rate_weight"]),
                float(config["loss"]["epsilon"]),
            )
            mask_loss = criterion(cloud_logits, cloud_target)
            total = losses["total"] + float(config["training"]["mask_loss_weight"]) * mask_loss
        if optimizer is not None and auxiliary_optimizer is not None:
            total.backward()
            optimizer.step()
            auxiliary_loss = codec.aux_loss()
            auxiliary_loss.backward()
            auxiliary_optimizer.step()
        batch_size = int(rgb.shape[0])
        totals["total"] += float(total.detach()) * batch_size
        totals["rd"] += float(losses["total"].detach()) * batch_size
        totals["rate"] += float(losses["rate"].detach()) * batch_size
        totals["distortion"] += float(losses["distortion"].detach()) * batch_size
        totals["mask"] += float(mask_loss.detach()) * batch_size
        samples += batch_size
    return {key: value / max(1, samples) for key, value in totals.items()}


def bootstrap_detector(config: dict[str, Any]) -> dict[str, Any]:
    import torch

    seed = int(config["runtime"]["seed"])
    _seed(seed)
    _configure_backends(config["runtime"])
    device = _device(config["runtime"]["device"])
    detector_config = config["method"]["detector"]
    detector = CloudDetector(
        input_channels=int(detector_config["input_channels"]),
        base_channels=int(detector_config["base_channels"]),
    ).to(device)
    codec = build_codec(config).to(device)
    training = config["training"]
    optimizer = torch.optim.Adam(
        list(codec.parameters()) + list(detector.parameters()),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    quantiles = [
        parameter
        for name, parameter in codec.named_parameters()
        if name.endswith("quantiles") and parameter.requires_grad
    ]
    auxiliary_optimizer = torch.optim.Adam(
        quantiles,
        lr=float(training["auxiliary_learning_rate"]),
    )
    if training["best_metric"] != "rd_loss":
        raise ValueError("training.best_metric must be rd_loss")
    scheduler = _scheduler(optimizer, training)
    train_loader = _loader(config, "train")
    val_loader = _loader(config, "val")
    output = _output_dir(config)
    best = float("inf")
    early_best = float("inf")
    stale = 0
    history = []
    epochs = int(training["epochs"])
    for epoch in range(1, epochs + 1):
        train_metrics = _joint_epoch(
            config,
            codec,
            detector,
            train_loader,
            device,
            optimizer,
            auxiliary_optimizer,
        )
        if not _should_validate(epoch, epochs, int(training["validate_every"])):
            history.append({"epoch": epoch, "train": train_metrics})
            continue
        with torch.no_grad():
            val_metrics = _joint_epoch(config, codec, detector, val_loader, device, None, None)
        scheduler.step(val_metrics["rd"])
        history.append({"epoch": epoch, "train": train_metrics, "validation": val_metrics})
        if val_metrics["rd"] <= best:
            best = val_metrics["rd"]
            _save(codec, output / "codec_best.pt", config, best)
            _save(detector, output / "mask_best.pt", config, best)
        if val_metrics["rd"] <= early_best - float(training["early_stopping_min_delta"]):
            early_best = val_metrics["rd"]
            stale = 0
        else:
            stale += 1
        if epoch >= int(training["min_epochs"]) and stale >= int(training["early_stopping_patience"]):
            break
    _save(codec, output / "codec_last.pt", config, history[-1]["train"]["rd"])
    _save(detector, output / "mask_last.pt", config, history[-1]["train"]["rd"])
    (output / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    return {
        "codec_checkpoint": str(output / "codec_best.pt"),
        "detector_checkpoint": str(output / "mask_best.pt"),
        "best_validation_rd_loss": best,
        "epochs": len(history),
    }


def _optimizer(model: Any, training: dict[str, Any]) -> tuple[Any, Any]:
    import torch

    named = dict(model.named_parameters())
    main = [parameter for parameter in named.values() if parameter.requires_grad]
    auxiliary = [
        parameter for name, parameter in named.items() if name.endswith("quantiles") and parameter.requires_grad
    ]
    optimizer = torch.optim.Adam(
        main,
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    auxiliary_optimizer = torch.optim.Adam(auxiliary, lr=float(training["auxiliary_learning_rate"]))
    return optimizer, auxiliary_optimizer


def _codec_epoch(
    config: dict[str, Any],
    model: Any,
    detector: Any,
    loader: Any,
    device: str,
    optimizer: Any | None,
    auxiliary_optimizer: Any | None,
) -> dict[str, float]:
    import torch

    if (optimizer is None) != (auxiliary_optimizer is None):
        raise ValueError("main and auxiliary optimizers must be provided together")
    training = optimizer is not None
    model.train(training)
    totals = {
        "total": 0.0,
        "rd": 0.0,
        "rate": 0.0,
        "distortion": 0.0,
    }
    samples = 0
    for batch in loader:
        rgb = batch["rgb"].to(device)
        detector_input = batch["detector"].to(device)
        if optimizer is not None and auxiliary_optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            auxiliary_optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            if detector is None:
                cloud_score = torch.zeros(
                    (rgb.shape[0], 1, rgb.shape[-2], rgb.shape[-1]),
                    device=rgb.device,
                    dtype=rgb.dtype,
                )
            else:
                cloud_score = torch.sigmoid(detector(detector_input))
        with _autocast(device, bool(config["runtime"]["amp"])):
            output = model(rgb)
            losses = codec_loss(
                output["likelihoods"],
                output["x_hat"],
                rgb,
                cloud_score,
                float(config["loss"]["rate_weight"]),
                float(config["loss"]["epsilon"]),
            )
            losses["rd"] = losses["rate"] + float(config["loss"]["rate_weight"]) * losses["distortion"]
        if optimizer is not None and auxiliary_optimizer is not None:
            losses["total"].backward()
            optimizer.step()
            auxiliary_loss = model.aux_loss()
            auxiliary_loss.backward()
            auxiliary_optimizer.step()
        batch_size = int(rgb.shape[0])
        for key in totals:
            if key in losses:
                totals[key] += float(losses[key].detach()) * batch_size
        samples += batch_size
    return {key: value / max(1, samples) for key, value in totals.items()}


def train_codec(config: dict[str, Any]) -> dict[str, Any]:
    import torch

    seed = int(config["runtime"]["seed"])
    _seed(seed)
    _configure_backends(config["runtime"])
    device = _device(config["runtime"]["device"])
    detector = None
    if config["loss"]["objective"] == "clear_weighted_mse":
        detector = load_frozen_detector(config, device)
    elif config["loss"]["objective"] != "uniform_mse":
        raise ValueError(f"unsupported distortion objective: {config['loss']['objective']}")
    model = build_codec(config).to(device)
    training = config["training"]
    optimizer, auxiliary_optimizer = _optimizer(model, training)
    if training["best_metric"] != "rd_loss":
        raise ValueError("training.best_metric must be rd_loss")
    scheduler = _scheduler(optimizer, training)
    train_loader = _loader(config, "train")
    val_loader = _loader(config, "val")
    output = _output_dir(config)
    best = float("inf")
    early_best = float("inf")
    stale = 0
    history = []
    for epoch in range(1, int(training["epochs"]) + 1):
        train_metrics = _codec_epoch(config, model, detector, train_loader, device, optimizer, auxiliary_optimizer)
        if not _should_validate(epoch, int(training["epochs"]), int(training["validate_every"])):
            history.append({"epoch": epoch, "train": train_metrics})
            continue
        with torch.no_grad():
            val_metrics = _codec_epoch(config, model, detector, val_loader, device, None, None)
        scheduler.step(val_metrics["rd"])
        history.append({"epoch": epoch, "train": train_metrics, "validation": val_metrics})
        if val_metrics["rd"] <= best:
            best = val_metrics["rd"]
            _save(model, output / "codec_best.pt", config, best)
        if val_metrics["rd"] <= early_best - float(training["early_stopping_min_delta"]):
            early_best = val_metrics["rd"]
            stale = 0
        else:
            stale += 1
        patience = training.get("early_stopping_patience")
        if patience is not None and epoch >= int(training["min_epochs"]) and stale >= int(patience):
            break
    _save(model, output / "codec_last.pt", config, history[-1]["train"]["rd"])
    (output / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    return {
        "checkpoint": str(output / "codec_best.pt"),
        "best_validation_rd_loss": best,
        "epochs": len(history),
    }


def train(config: dict[str, Any]) -> dict[str, Any]:
    if config["experiment"]["task"] == "bootstrap":
        return bootstrap_detector(config)
    return train_codec(config)
