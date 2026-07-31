from typing import Any

import numpy as np


def clear_weighted_distortion_numpy(
    reconstruction: np.ndarray,
    target: np.ndarray,
    cloud_score: np.ndarray,
    epsilon: float = 1.0e-8,
) -> float:
    if reconstruction.shape != target.shape:
        raise ValueError("reconstruction and target shapes differ")
    if reconstruction.ndim < 3:
        raise ValueError("images must have channel and spatial dimensions")
    error = np.mean(np.square(reconstruction - target), axis=-3, keepdims=True)
    weight = 1.0 - np.asarray(cloud_score)
    if weight.shape != error.shape:
        weight = np.broadcast_to(weight, error.shape)
    return float(np.sum(error * weight) / (np.sum(weight) + epsilon))


def clear_weighted_distortion(reconstruction: Any, target: Any, cloud_score: Any, epsilon: float = 1.0e-8) -> Any:
    # Paper Clear-Weighted Training Objective section normalizes this masked error.
    import torch

    if reconstruction.shape != target.shape:
        raise ValueError("reconstruction and target shapes differ")
    error = torch.mean(torch.square(reconstruction - target), dim=1, keepdim=True)
    weight = 1.0 - cloud_score
    return torch.sum(error * weight) / (torch.sum(weight) + epsilon)


def rate_proxy(likelihoods: Any, pixels: int) -> Any:
    import torch

    if pixels <= 0:
        raise ValueError("pixels must be positive")
    total = None
    values = likelihoods.values() if isinstance(likelihoods, dict) else likelihoods
    for likelihood in values:
        bits = -torch.log2(likelihood.clamp(min=1.0e-9)).sum()
        total = bits if total is None else total + bits
    if total is None:
        raise ValueError("likelihood collection is empty")
    return total / pixels


def codec_loss(
    likelihoods: Any,
    reconstruction: Any,
    target: Any,
    cloud_score: Any,
    rate_weight: float,
    epsilon: float = 1.0e-8,
) -> dict[str, Any]:
    pixels = target.shape[0] * target.shape[-2] * target.shape[-1]
    rate = rate_proxy(likelihoods, pixels)
    distortion = clear_weighted_distortion(reconstruction, target, cloud_score, epsilon)
    return {"total": rate + rate_weight * distortion, "rate": rate, "distortion": distortion}
