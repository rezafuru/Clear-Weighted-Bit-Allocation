from collections.abc import Sequence
from typing import Any

from torch import Tensor, nn

LAYER_HEADER_BYTES = 16
IMAGE_PIXELS = 256 * 256


class NativeReadout(nn.Module):
    def __init__(self, input_channels: int = 384) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(input_channels, 128, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 1),
        )

    def forward(self, side_parameters: Tensor) -> Tensor:
        return self.net(side_parameters)


def predicted_clear_pixels(logits: Tensor) -> Tensor:
    if logits.ndim != 4 or logits.shape[1] != 1:
        raise ValueError("readout logits must have shape [B, 1, H, W]")
    cloud_fraction = logits.sigmoid().mean(dim=(1, 2, 3))
    return IMAGE_PIXELS * (1.0 - cloud_fraction)


def stream_byte_counts(
    strings: Sequence[Sequence[bytes]],
    batch_size: int,
) -> tuple[tuple[int, int, int], ...]:
    if len(strings) != 3:
        raise ValueError("improved-checkerboard output must contain anchor, non-anchor, and hyperlatent streams")
    if any(len(stream) != batch_size for stream in strings):
        raise ValueError("entropy stream batch sizes differ")
    if any(not isinstance(value, bytes | bytearray) for stream in strings for value in stream):
        raise TypeError("entropy streams must contain bytes")
    return tuple(
        (len(strings[0][image]), len(strings[1][image]), len(strings[2][image])) for image in range(batch_size)
    )


def progressive_byte_counts(
    strings: Sequence[Sequence[bytes]],
    batch_size: int,
    header_bytes: int = LAYER_HEADER_BYTES,
) -> tuple[tuple[int, int], ...]:
    if type(header_bytes) is not int or header_bytes < 0:
        raise ValueError("header bytes must be a nonnegative integer")
    return tuple(
        (anchor + hyperlatent + header_bytes, non_anchor + header_bytes)
        for anchor, non_anchor, hyperlatent in stream_byte_counts(strings, batch_size)
    )


def capture_side_parameters(codec: Any, inputs: Tensor) -> tuple[Tensor, dict[str, Any]]:
    captured: list[Tensor] = []

    def capture(_module: nn.Module, _inputs: tuple[Tensor, ...], output: Tensor) -> None:
        captured.append(output.detach())

    hyper = codec.latent_codec.latent_codec["hyper"]
    handle = hyper.h_s.register_forward_hook(capture)
    try:
        compressed = codec.compress(inputs)
    finally:
        handle.remove()
    if len(captured) != 1:
        raise RuntimeError(f"compressor produced {len(captured)} side-parameter tensors")
    return captured[0], compressed


def decode_base(codec: Any, strings: Sequence[Sequence[bytes]], shape: dict[str, Any]) -> Tensor:
    if len(strings) != 3:
        raise ValueError("improved-checkerboard output must contain anchor, non-anchor, and hyperlatent streams")
    anchor_strings, _non_anchor_strings, hyperlatent_strings = strings
    hyper = codec.latent_codec.latent_codec["hyper"]
    checkerboard = codec.latent_codec.latent_codec["y"]
    side_parameters = hyper.decompress([hyperlatent_strings], shape["hyper"])["params"]
    channels, height, width = (int(value) for value in shape["y"])
    batch_size = len(anchor_strings)
    decoded = side_parameters.new_zeros((2, batch_size, channels, height, width // 2))
    side = checkerboard.unembed(side_parameters)

    context = checkerboard.unembed(checkerboard.context_prediction(checkerboard.embed(decoded)))[0]
    context = checkerboard._mask_all(context)
    parameters = checkerboard.entropy_parameters_anchor(checkerboard.merge(context, side[0]))
    anchor = checkerboard.latent_codec["y"].decompress(
        [anchor_strings],
        (height, width // 2),
        parameters,
    )
    decoded[0] = anchor["y_hat"]

    context = checkerboard.unembed(checkerboard.context_prediction(checkerboard.embed(decoded)))[1]
    parameters = checkerboard.entropy_parameters_non_anchor(checkerboard.merge(context, side[1]))
    _scales, means = checkerboard.latent_codec["y"]._chunk(parameters)
    decoded[1] = means
    return codec.g_s(checkerboard.embed(decoded))
