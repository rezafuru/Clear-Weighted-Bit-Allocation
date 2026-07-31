from typing import Any

import torch
import torch.nn.functional as functional
from torch import nn

from clear_weighted_codec.checkpoints import load_module_checkpoint
from clear_weighted_codec.config import resolve_path


class DoubleConv(nn.Module):
    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, padding=1),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_channels, output_channels, 3, padding=1),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.block(value)


class CloudDetector(nn.Module):
    def __init__(self, input_channels: int = 4, base_channels: int = 64) -> None:
        super().__init__()
        self.enc1 = DoubleConv(input_channels, base_channels)
        self.enc2 = DoubleConv(base_channels, base_channels * 2)
        self.enc3 = DoubleConv(base_channels * 2, base_channels * 4)
        self.enc4 = DoubleConv(base_channels * 4, base_channels * 8)
        self.pool = nn.MaxPool2d(2)
        self.dec3 = DoubleConv(base_channels * 12, base_channels * 4)
        self.dec2 = DoubleConv(base_channels * 6, base_channels * 2)
        self.dec1 = DoubleConv(base_channels * 3, base_channels)
        self.out_conv = nn.Conv2d(base_channels, 1, 1)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        level1 = self.enc1(value)
        level2 = self.enc2(self.pool(level1))
        level3 = self.enc3(self.pool(level2))
        level4 = self.enc4(self.pool(level3))
        value = functional.interpolate(level4, size=level3.shape[-2:], mode="bilinear", align_corners=False)
        value = self.dec3(torch.cat([value, level3], dim=1))
        value = functional.interpolate(value, size=level2.shape[-2:], mode="bilinear", align_corners=False)
        value = self.dec2(torch.cat([value, level2], dim=1))
        value = functional.interpolate(value, size=level1.shape[-2:], mode="bilinear", align_corners=False)
        return self.out_conv(self.dec1(torch.cat([value, level1], dim=1)))


def load_frozen_detector(config: dict[str, Any], device: str) -> CloudDetector:
    detector_config = config["method"]["detector"]
    detector = CloudDetector(
        input_channels=int(detector_config["input_channels"]),
        base_channels=int(detector_config["base_channels"]),
    ).to(device)
    checkpoint_path = detector_config.get("checkpoint")
    if not checkpoint_path:
        raise ValueError("method.detector.checkpoint is required")
    load_module_checkpoint(detector, resolve_path(config, checkpoint_path), device=device)
    detector.eval()
    for parameter in detector.parameters():
        parameter.requires_grad = False
    return detector
