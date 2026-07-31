from collections.abc import Mapping
from typing import Any

from compressai.entropy_models import EntropyBottleneck
from compressai.latent_codecs import (
    CheckerboardLatentCodec,
    GaussianConditionalLatentCodec,
    HyperLatentCodec,
    HyperpriorLatentCodec,
    LatentCodec,
)
from compressai.layers import (
    CheckerboardMaskedConv2d,
    ResidualBlock,
    ResidualBlockUpsample,
    ResidualBlockWithStride,
    conv3x3,
    subpel_conv3x3,
)
from compressai.models.base import SimpleVAECompressionModel
from compressai.ops import quantize_ste
from torch import Tensor, nn

from clear_weighted_codec.checkpoints import load_module_checkpoint, normalize_state_dict
from clear_weighted_codec.config import resolve_path
from clear_weighted_codec.entropy import configure_entropy_backend

ENCODER_PRESETS: dict[str, dict[str, int | None]] = {
    "full": {
        "N": 192,
        "M": 192,
        "entropy_parameter_width": None,
        "context_kernel": 5,
        "hyper_synthesis_width": None,
        "synthesis_width": 192,
    },
    "half": {
        "N": 128,
        "M": 192,
        "entropy_parameter_width": 384,
        "context_kernel": 5,
        "hyper_synthesis_width": 128,
        "synthesis_width": 192,
    },
    "quarter": {
        "N": 96,
        "M": 192,
        "entropy_parameter_width": 256,
        "context_kernel": 3,
        "hyper_synthesis_width": 96,
        "synthesis_width": 192,
    },
}


class DualParameterCheckerboard(CheckerboardLatentCodec):
    def __init__(
        self,
        latent_codec: Mapping[str, LatentCodec],
        entropy_parameters_anchor: nn.Module,
        entropy_parameters_non_anchor: nn.Module,
        context_prediction: CheckerboardMaskedConv2d,
    ) -> None:
        super().__init__(
            latent_codec=latent_codec,
            entropy_parameters=nn.Identity(),
            context_prediction=context_prediction,
            anchor_parity="even",
            forward_method="twopass",
        )
        self.entropy_parameters_anchor = entropy_parameters_anchor
        self.entropy_parameters_non_anchor = entropy_parameters_non_anchor

    def parameter_network(self, step: str) -> nn.Module:
        return self.entropy_parameters_anchor if step == "anchor" else self.entropy_parameters_non_anchor

    # Paper Progressive Codec Interface section uses these two checkerboard passes.
    def forward(self, y: Tensor, side_params: Tensor) -> dict[str, Any]:
        batch, channels, height, width = y.shape
        parameters = y.new_zeros((batch, channels * 2, height, width))
        gaussian: Any = self.latent_codec["y"]
        decoded: list[Tensor] = []
        for step in ("anchor", "non_anchor"):
            context = self._y_ctx_zero(y) if step == "anchor" else self.context_prediction(decoded[0])
            current_parameters = self.parameter_network(step)(self.merge(context, side_params))
            self._copy(parameters, current_parameters, step)
            current_parameters = self._keep_only(current_parameters, step)
            current_latent = self._keep_only(y, step)
            _, means = gaussian._chunk(current_parameters)
            decoded.append(self._keep_only(quantize_ste(current_latent - means) + means, step))
        latent_out = gaussian(y, parameters)
        return {
            "likelihoods": {"y": latent_out["likelihoods"]["y"]},
            "y_hat": decoded[0] + decoded[1],
        }

    def compress(self, y: Tensor, side_params: Tensor) -> dict[str, Any]:
        batch, channels, height, width = y.shape
        decoded = side_params.new_zeros((2, batch, channels, height, width // 2))
        side = self.unembed(side_params)
        split_latent = self.unembed(y)
        streams: list[Any] = [None, None]
        for index, step in enumerate(("anchor", "non_anchor")):
            context = self.unembed(self.context_prediction(self.embed(decoded)))[index]
            if step == "anchor":
                context = self._mask_all(context)
            parameters = self.parameter_network(step)(self.merge(context, side[index]))
            output = self.latent_codec["y"].compress(split_latent[index], parameters)
            decoded[index] = output["y_hat"]
            [streams[index]] = output["strings"]
        latent_hat = self.embed(decoded)
        return {"strings": streams, "shape": latent_hat.shape[1:], "y_hat": latent_hat}

    def decompress(
        self,
        strings: list[list[bytes]],
        shape: tuple[int, ...],
        side_params: Tensor,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if len(strings) != 2:
            raise ValueError("checkerboard stream requires anchor and non-anchor payloads")
        batch = len(strings[0])
        if any(len(stream) != batch for stream in strings):
            raise ValueError("checkerboard payload batch sizes differ")
        channels, height, width = shape
        decoded = side_params.new_zeros((2, batch, channels, height, width // 2))
        side = self.unembed(side_params)
        for index, step in enumerate(("anchor", "non_anchor")):
            context = self.unembed(self.context_prediction(self.embed(decoded)))[index]
            if step == "anchor":
                context = self._mask_all(context)
            parameters = self.parameter_network(step)(self.merge(context, side[index]))
            output = self.latent_codec["y"].decompress([strings[index]], (height, width // 2), parameters)
            decoded[index] = output["y_hat"]
        return {"y_hat": self.embed(decoded)}


def _parameter_network(channels: int, hidden: int | None) -> nn.Sequential:
    if hidden is None:
        return nn.Sequential(
            nn.Conv2d(4 * channels, 10 * channels // 3, 1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(10 * channels // 3, 8 * channels // 3, 1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(8 * channels // 3, 2 * channels, 1),
        )
    return nn.Sequential(
        nn.Conv2d(4 * channels, hidden, 1),
        nn.LeakyReLU(inplace=True),
        nn.Conv2d(hidden, hidden, 1),
        nn.LeakyReLU(inplace=True),
        nn.Conv2d(hidden, 2 * channels, 1),
    )


class ImprovedCheckerboard(SimpleVAECompressionModel):
    def __init__(
        self,
        N: int = 192,
        M: int = 192,
        entropy_parameter_width: int | None = None,
        context_kernel: int = 5,
        hyper_synthesis_width: int | None = None,
        synthesis_width: int = 192,
    ) -> None:
        super().__init__()
        self.N = N
        self.M = M
        self.g_a = nn.Sequential(
            ResidualBlockWithStride(3, N, stride=2),
            ResidualBlock(N, N),
            ResidualBlockWithStride(N, N, stride=2),
            ResidualBlock(N, N),
            ResidualBlockWithStride(N, N, stride=2),
            ResidualBlock(N, N),
            conv3x3(N, M, stride=2),
        )
        self.g_s = nn.Sequential(
            ResidualBlock(M, synthesis_width),
            ResidualBlockUpsample(synthesis_width, synthesis_width, 2),
            ResidualBlock(synthesis_width, synthesis_width),
            ResidualBlockUpsample(synthesis_width, synthesis_width, 2),
            ResidualBlock(synthesis_width, synthesis_width),
            ResidualBlockUpsample(synthesis_width, synthesis_width, 2),
            ResidualBlock(synthesis_width, synthesis_width),
            subpel_conv3x3(synthesis_width, 3, 2),
        )
        hyper_analysis = nn.Sequential(
            conv3x3(M, N),
            nn.LeakyReLU(inplace=True),
            conv3x3(N, N),
            nn.LeakyReLU(inplace=True),
            conv3x3(N, N, stride=2),
            nn.LeakyReLU(inplace=True),
            conv3x3(N, N),
            nn.LeakyReLU(inplace=True),
            conv3x3(N, N, stride=2),
        )
        hyper_synthesis = self._hyper_synthesis(N, M, hyper_synthesis_width)
        self.latent_codec = HyperpriorLatentCodec(
            latent_codec={
                "y": DualParameterCheckerboard(
                    latent_codec={"y": GaussianConditionalLatentCodec(quantizer="ste")},
                    entropy_parameters_anchor=_parameter_network(M, entropy_parameter_width),
                    entropy_parameters_non_anchor=_parameter_network(M, entropy_parameter_width),
                    context_prediction=CheckerboardMaskedConv2d(
                        M,
                        2 * M,
                        kernel_size=context_kernel,
                        stride=1,
                        padding=context_kernel // 2,
                    ),
                ),
                "hyper": HyperLatentCodec(
                    entropy_bottleneck=EntropyBottleneck(N),
                    h_a=hyper_analysis,
                    h_s=hyper_synthesis,
                    quantizer="ste",
                ),
            }
        )

    @staticmethod
    def _hyper_synthesis(N: int, M: int, width: int | None) -> nn.Sequential:
        if width is None:
            return nn.Sequential(
                conv3x3(N, N),
                nn.LeakyReLU(inplace=True),
                subpel_conv3x3(N, N, 2),
                nn.LeakyReLU(inplace=True),
                conv3x3(N, 3 * N // 2),
                nn.LeakyReLU(inplace=True),
                subpel_conv3x3(3 * N // 2, 3 * N // 2, 2),
                nn.LeakyReLU(inplace=True),
                conv3x3(3 * N // 2, 2 * M),
            )
        return nn.Sequential(
            conv3x3(N, width),
            nn.LeakyReLU(inplace=True),
            subpel_conv3x3(width, width, 2),
            nn.LeakyReLU(inplace=True),
            conv3x3(width, width),
            nn.LeakyReLU(inplace=True),
            subpel_conv3x3(width, width, 2),
            nn.LeakyReLU(inplace=True),
            conv3x3(width, 2 * M),
        )

    def forward(self, x: Tensor) -> dict[str, Any]:
        latent = self.g_a(x)
        output = self.latent_codec(latent)
        return {
            "x_hat": self.g_s(output["y_hat"]),
            "likelihoods": output["likelihoods"],
            "y": latent,
            "y_hat": output["y_hat"],
        }

    @classmethod
    def from_state_dict(cls, state_dict: Mapping[str, Tensor]) -> "ImprovedCheckerboard":
        state_dict = normalize_state_dict(state_dict)
        M = int(state_dict["g_a.6.weight"].shape[0])
        N = int(state_dict["latent_codec.hyper.h_a.8.weight"].shape[0])
        synthesis_width = int(state_dict["g_s.0.conv1.weight"].shape[0])
        context_kernel = int(state_dict["latent_codec.y.context_prediction.weight"].shape[-1])
        entropy_width0 = int(state_dict["latent_codec.y.entropy_parameters_anchor.0.weight"].shape[0])
        entropy_width2 = int(state_dict["latent_codec.y.entropy_parameters_anchor.2.weight"].shape[0])
        entropy_parameter_width = None
        if entropy_width0 == entropy_width2:
            entropy_parameter_width = entropy_width0
        elif (entropy_width0, entropy_width2) != (10 * M // 3, 8 * M // 3):
            raise ValueError("checkpoint entropy-parameter widths are unsupported")
        hyper_width0 = int(state_dict["latent_codec.hyper.h_s.0.weight"].shape[0])
        hyper_width4 = int(state_dict["latent_codec.hyper.h_s.4.weight"].shape[0])
        hyper_synthesis_width = None
        if hyper_width0 == hyper_width4:
            hyper_synthesis_width = hyper_width0
        elif (hyper_width0, hyper_width4) != (N, 3 * N // 2):
            raise ValueError("checkpoint hyper-synthesis widths are unsupported")
        model = cls(
            N=N,
            M=M,
            entropy_parameter_width=entropy_parameter_width,
            context_kernel=context_kernel,
            hyper_synthesis_width=hyper_synthesis_width,
            synthesis_width=synthesis_width,
        )
        model.load_state_dict(state_dict, strict=True)
        return model


def build_codec(config: dict[str, Any]) -> nn.Module:
    model_config = config["model"]
    family = model_config["family"]
    if family == "improved_checkerboard":
        preset: dict[str, Any] = dict(ENCODER_PRESETS[model_config["encoder_size"]])
        mapping = {
            "N": "N",
            "M": "M",
            "entropy_parameter_width": "entropy_parameter_width",
            "context_kernel": "context_kernel",
            "hyper_synthesis_width": "hyper_synthesis_width",
            "synthesis_width": "synthesis_width",
        }
        for source, target in mapping.items():
            if source in model_config:
                preset[target] = model_config[source]
        model: nn.Module = ImprovedCheckerboard(**preset)
    elif family == "compressai_mbt2018_mean":
        from compressai.zoo import mbt2018_mean

        model = mbt2018_mean(quality=int(model_config.get("quality", 6)), pretrained=False)
    elif family == "compressai_elic2022_official":
        from compressai.models import Elic2022Official

        model = Elic2022Official(
            N=int(model_config.get("N", 192)),
            M=int(model_config.get("M", 320)),
            groups=[int(value) for value in model_config.get("groups", [16, 16, 32, 64, 192])],
        )
    else:
        raise ValueError(f"unsupported codec family: {family}")
    configure_entropy_backend(model, model_config.get("entropy_backend", "ranskit"))
    checkpoint_path = model_config.get("checkpoint")
    if checkpoint_path:
        load_module_checkpoint(model, resolve_path(config, checkpoint_path))
    return model


def encoded_bits(strings: Any) -> list[int]:
    # Paper real-byte evaluation counts every emitted stream.
    totals: list[int] | None = None

    def visit(value: Any) -> None:
        nonlocal totals
        if isinstance(value, Mapping):
            for child in value.values():
                visit(child)
            return
        if isinstance(value, list | tuple):
            if value and all(isinstance(item, bytes | bytearray) for item in value):
                if totals is None:
                    totals = [0] * len(value)
                if len(totals) != len(value):
                    raise ValueError("encoded stream batch sizes differ")
                for index, item in enumerate(value):
                    totals[index] += len(item) * 8
                return
            for child in value:
                visit(child)
            return
        raise TypeError(f"unsupported encoded payload: {type(value)!r}")

    visit(strings)
    return totals or []
