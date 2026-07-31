import csv
import hashlib
import importlib
import json
import platform
import re
import statistics
import subprocess
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np

from clear_weighted_codec.checkpoints import file_digest
from clear_weighted_codec.codec import ENCODER_PRESETS, build_codec
from clear_weighted_codec.data import AllClearDataset, valprop_indexes
from clear_weighted_codec.entropy import (
    compatibility_entropy_coder,
    native_int32,
    prepare_entropy_backend,
    prepared_entropy_coder,
)

Z_TAG = "hyper"
Y_TAG = "main"


class SensorTile:
    def __init__(self, image: Any, image_size: int, margin: int) -> None:
        value = image.detach().squeeze(0).clamp(0.0, 1.0).cpu().numpy()
        if value.shape != (3, image_size, image_size):
            raise ValueError(f"system input has shape {value.shape}, expected {(3, image_size, image_size)}")
        offset = margin // 2
        array = np.ascontiguousarray(value.transpose(1, 2, 0))
        padding = ((offset, margin - offset), (offset, margin - offset), (0, 0))
        self.raw = (np.pad(array, padding, mode="edge") * 4095.0).round().clip(0, 4095).astype(np.uint16)
        self.image_size = image_size
        self.offset = offset

    def load(self) -> Any:
        import torch

        end = self.offset + self.image_size
        patch = self.raw[self.offset : end, self.offset : end]
        array = patch.astype(np.float32) / 4095.0
        channels = np.ascontiguousarray(array.transpose(2, 0, 1))
        return torch.from_numpy(channels).unsqueeze(0)


def _root(config: dict[str, Any], value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else Path(config["_project_root"]) / path


def _submodules(model: Any) -> tuple[Any, Any, Any]:
    hyper = model.latent_codec.latent_codec["hyper"]
    checkerboard = model.latent_codec.latent_codec["y"]
    gaussian = checkerboard.latent_codec["y"]
    return hyper, checkerboard, gaussian


def _medians(entropy_bottleneck: Any, latent: Any) -> Any:
    value = entropy_bottleneck._get_medians().detach()
    spatial = len(latent.size()) - 2
    value = entropy_bottleneck._extend_ndims(value, spatial)
    return value.expand(latent.size(0), *([-1] * (spatial + 1)))


class EncodePipeline:
    def __init__(
        self,
        model: Any,
        device: str,
        precision: str,
        retained_coders: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.device = device
        self.precision = precision
        self.hyper, self.checkerboard, self.gaussian = _submodules(model)
        self.backend = model._entropy_backend
        self.retained_coders = retained_coders
        self.entropy_models = {
            Z_TAG: self.hyper.entropy_bottleneck,
            Y_TAG: self.gaussian.gaussian_conditional,
        }

    def device_value(self, host_value: Any) -> Any:
        value = host_value.to(self.device)
        return value.half() if self.precision == "fp16" else value

    def symbols(self, value: Any) -> list[tuple[str, Any, Any]]:
        import torch

        with torch.no_grad():
            latent = self.model.g_a(value)
            entropy_bottleneck = self.hyper.entropy_bottleneck
            hyper_latent = self.hyper.h_a(latent)
            indexes = entropy_bottleneck._build_indexes(hyper_latent.size()).to(hyper_latent.device)
            medians = _medians(entropy_bottleneck, hyper_latent)
            hyper_symbols = entropy_bottleneck.quantize(hyper_latent, "symbols", medians)
            hyper_hat = entropy_bottleneck.quantize(hyper_latent, "dequantize", medians)
            side = self.hyper.h_s(hyper_hat)
            batch, channels, height, width = latent.shape
            decoded = side.new_zeros((2, batch, channels, height, width // 2))
            side_split = self.checkerboard.unembed(side)
            latent_split = self.checkerboard.unembed(latent)
            gaussian_conditional = self.gaussian.gaussian_conditional
            main = []
            for index, step in enumerate(("anchor", "non_anchor")):
                context = self.checkerboard.unembed(
                    self.checkerboard.context_prediction(self.checkerboard.embed(decoded))
                )[index]
                if index == 0:
                    context = self.checkerboard._mask_all(context)
                parameters = self.checkerboard.parameter_network(step)(
                    self.checkerboard.merge(context, side_split[index])
                )
                scales, means = self.gaussian._chunk(self.gaussian.entropy_parameters(parameters))
                main_indexes = gaussian_conditional.build_indexes(scales)
                main_symbols = gaussian_conditional.quantize(latent_split[index], "symbols", means)
                decoded[index] = gaussian_conditional.quantize(latent_split[index], "dequantize", means)
                main.append((main_symbols, main_indexes))
        return [
            (Z_TAG, hyper_symbols, indexes),
            (Y_TAG, main[0][0], main[0][1]),
            (Y_TAG, main[1][0], main[1][1]),
        ]

    def host(self, streams: list[tuple[str, Any, Any]]) -> list[tuple[str, np.ndarray, np.ndarray]]:
        return [
            (
                tag,
                native_int32(symbols).reshape(-1),
                native_int32(indexes).reshape(-1),
            )
            for tag, symbols, indexes in streams
        ]

    def encode(self, streams: list[tuple[str, np.ndarray, np.ndarray]]) -> list[bytes]:
        result = []
        for tag, symbols, indexes in streams:
            entropy_model = self.entropy_models[tag]
            symbol_array = native_int32(symbols).reshape(-1)
            index_array = native_int32(indexes).reshape(-1)
            if self.retained_coders is not None:
                result.append(bytes(self.retained_coders[tag]["coder"].encode(symbol_array, index_array)))
            elif self.backend == "ranskit":
                result.append(bytes(prepared_entropy_coder(entropy_model).encode(symbol_array, index_array)))
            else:
                coder = (
                    compatibility_entropy_coder(entropy_model)
                    if self.backend == "ranskit_compat"
                    else entropy_model.entropy_coder
                )
                result.append(
                    bytes(
                        coder.encode_with_indexes(
                            symbol_array.tolist(),
                            index_array.tolist(),
                            native_int32(entropy_model._quantized_cdf).tolist(),
                            native_int32(entropy_model._cdf_length).reshape(-1).tolist(),
                            native_int32(entropy_model._offset).reshape(-1).tolist(),
                        )
                    )
                )
        return result

    def run(self, host_value: Any) -> list[bytes]:
        device_value = self.device_value(host_value)
        return self.encode(self.host(self.symbols(device_value)))


class FastSymbols:
    # Paper onboard path applies the five measured execution transformations.
    def __init__(self, pipeline: EncodePipeline, channels_last: bool) -> None:
        import torch

        self.pipeline = pipeline
        self.model = pipeline.model
        self.hyper = pipeline.hyper
        self.checkerboard = pipeline.checkerboard
        self.gaussian = pipeline.gaussian
        self.device = pipeline.device
        self.channels_last = channels_last
        if channels_last:
            for module in (
                self.model.g_a,
                self.hyper.h_a,
                self.hyper.h_s,
                self.checkerboard.context_prediction,
                self.checkerboard.entropy_parameters_anchor,
                self.checkerboard.entropy_parameters_non_anchor,
            ):
                module.to(memory_format=torch.channels_last)
        scale_table = self.gaussian.gaussian_conditional.scale_table
        self.boundaries = scale_table.detach().to(self.device, dtype=torch.float32)[:-1].contiguous()
        self.hyper_indexes: Any = None
        self.hyper_medians: Any = None

    def _static_hyper(self, latent: Any) -> None:
        entropy_bottleneck = self.hyper.entropy_bottleneck
        if self.hyper_indexes is not None and self.hyper_indexes.shape == latent.shape:
            return
        self.hyper_indexes = entropy_bottleneck._build_indexes(latent.size()).to(latent.device)
        self.hyper_medians = _medians(entropy_bottleneck, latent).detach().clone()

    def _indexes(self, scales: Any) -> Any:
        import torch

        scales = self.gaussian.gaussian_conditional.lower_bound_scale(scales)
        return torch.bucketize(scales.float().contiguous(), self.boundaries, out_int32=True)

    def symbols(self, value: Any) -> list[tuple[str, Any, Any]]:
        import torch

        if self.channels_last:
            value = value.contiguous(memory_format=torch.channels_last)
        with torch.no_grad():
            latent = self.model.g_a(value)
            entropy_bottleneck = self.hyper.entropy_bottleneck
            hyper_latent = self.hyper.h_a(latent)
            self._static_hyper(hyper_latent)
            hyper_symbols = entropy_bottleneck.quantize(hyper_latent, "symbols", self.hyper_medians)
            hyper_hat = entropy_bottleneck.quantize(hyper_latent, "dequantize", self.hyper_medians)
            side = self.hyper.h_s(hyper_hat)
            batch, channels, height, width = latent.shape
            decoded = side.new_zeros((2, batch, channels, height, width // 2))
            side_split = self.checkerboard.unembed(side)
            latent_split = self.checkerboard.unembed(latent)
            gaussian_conditional = self.gaussian.gaussian_conditional
            main = []
            for index, step in enumerate(("anchor", "non_anchor")):
                if index == 0:
                    context = side.new_zeros((batch, 2 * channels, height, width // 2))
                else:
                    context = self.checkerboard.unembed(
                        self.checkerboard.context_prediction(self.checkerboard.embed(decoded))
                    )[index]
                parameters = self.checkerboard.parameter_network(step)(
                    self.checkerboard.merge(context, side_split[index])
                )
                scales, means = self.gaussian._chunk(self.gaussian.entropy_parameters(parameters))
                main_indexes = self._indexes(scales)
                main_symbols = gaussian_conditional.quantize(latent_split[index], "symbols", means)
                decoded[index] = gaussian_conditional.quantize(latent_split[index], "dequantize", means)
                main.append((main_symbols, main_indexes))
        return [
            (Z_TAG, hyper_symbols, self.hyper_indexes),
            (Y_TAG, main[0][0], main[0][1]),
            (Y_TAG, main[1][0], main[1][1]),
        ]


class GraphedSymbols:
    def __init__(self, encoder: FastSymbols, example: Any, warmup: int = 3) -> None:
        import torch

        if not str(encoder.device).startswith("cuda"):
            raise ValueError("CUDA graph capture requires a CUDA device")
        self.encoder = encoder
        self.static_input = example.detach().clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(warmup):
                encoder.symbols(self.static_input)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.static_output = encoder.symbols(self.static_input)

    def symbols(self, value: Any) -> list[tuple[str, Any, Any]]:
        self.static_input.copy_(value)
        self.graph.replay()
        return self.static_output


def _equal(
    reference: list[tuple[str, Any, Any]],
    candidate: list[tuple[str, Any, Any]],
) -> bool:
    import torch

    if len(reference) != len(candidate):
        return False
    for (reference_tag, reference_symbols, reference_indexes), (
        candidate_tag,
        candidate_symbols,
        candidate_indexes,
    ) in zip(reference, candidate):
        if reference_tag != candidate_tag:
            return False
        if not torch.equal(reference_symbols.int(), candidate_symbols.int()):
            return False
        if not torch.equal(reference_indexes.int(), candidate_indexes.int()):
            return False
    return True


def _timings(function: Any, warmup: int, iterations: int, cuda: bool) -> list[float]:
    import torch

    for _ in range(warmup):
        function()
    if cuda:
        torch.cuda.synchronize()
    values = []
    for _ in range(iterations):
        start = time.perf_counter_ns()
        function()
        if cuda:
            torch.cuda.synchronize()
        values.append((time.perf_counter_ns() - start) / 1.0e6)
    return values


def _single_stream(value: Any) -> bytes:
    if isinstance(value, bytes | bytearray):
        return bytes(value)
    if isinstance(value, list | tuple) and len(value) == 1 and isinstance(value[0], bytes | bytearray):
        return bytes(value[0])
    raise ValueError("production compression returned an unexpected stream layout")


def _production_bytes(output: Any) -> list[bytes]:
    streams = output.get("strings") if isinstance(output, dict) else None
    if not isinstance(streams, list | tuple) or len(streams) != 3:
        raise ValueError("production compression must return two main streams and one hyper stream")
    return [_single_stream(streams[2]), _single_stream(streams[0]), _single_stream(streams[1])]


def _model_digest(model: Any) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(name.encode("utf-8"))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def _command(command: list[str]) -> str:
    try:
        completed = subprocess.run(command, check=True, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(f"hardware attestation command failed: {' '.join(command)}") from error
    return (completed.stdout + completed.stderr).strip()


def _frequency(path: Path) -> int:
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError) as error:
        raise RuntimeError(f"cannot read clock attestation: {path}") from error


def _shown_clock(output: str, label: str) -> dict[str, int]:
    line = next((line for line in output.splitlines() if re.search(rf"\b{re.escape(label)}\b", line)), None)
    if line is None:
        raise RuntimeError(f"jetson_clocks output does not report {label}")
    values = {
        name.lower(): int(value)
        for name, value in re.findall(r"\b(MinFreq|MaxFreq|CurrentFreq|FreqOverride)\s*=\s*(\d+)\b", line)
    }
    if not {"minfreq", "maxfreq", "currentfreq"}.issubset(values):
        raise RuntimeError(f"jetson_clocks output has incomplete {label} frequencies")
    return values


def _hardware_attestation(system: dict[str, Any], device: str, torch: Any) -> dict[str, Any]:
    hostname = platform.node().split(".", maxsplit=1)[0]
    if hostname != system["hostname"]:
        raise RuntimeError(f"system hostname is {hostname}, expected {system['hostname']}")
    model_path = Path(system["platform_model_path"])
    try:
        model = model_path.read_bytes().replace(b"\0", b"").decode("utf-8").strip()
    except (OSError, UnicodeDecodeError) as error:
        raise RuntimeError(f"cannot read Jetson model identity: {model_path}") from error
    if system["platform_model_contains"] not in model:
        raise RuntimeError(f"platform model is {model!r}, expected {system['platform_model_contains']!r}")
    cuda_name = str(torch.cuda.get_device_name(device))
    if system["cuda_name_contains"] not in cuda_name:
        raise RuntimeError(f"CUDA device is {cuda_name!r}, expected {system['cuda_name_contains']!r}")
    power_output = _command(["nvpmodel", "-q"])
    power_match = re.search(r"NV Power Mode:\s*(\S+)", power_output)
    if power_match is None or power_match.group(1) != system["power_mode"]:
        raise RuntimeError(f"active nvpmodel mode differs from {system['power_mode']}")
    clock_output = _command(["sudo", "-n", "jetson_clocks", "--show"])
    gpu_root = Path(system["gpu_devfreq_path"])
    gpu_frequencies = {name: _frequency(gpu_root / f"{name}_freq") for name in ("min", "max", "cur")}
    expected_gpu_frequency = int(system["gpu_locked_frequency_hz"])
    if any(value != expected_gpu_frequency for value in gpu_frequencies.values()):
        raise RuntimeError(f"GPU clocks are not locked at maximum: {gpu_frequencies}")
    emc_frequencies = _shown_clock(clock_output, "EMC")
    expected_emc_frequency = int(system["emc_locked_frequency_hz"])
    if (
        emc_frequencies["minfreq"] > expected_emc_frequency
        or emc_frequencies["maxfreq"] != expected_emc_frequency
        or emc_frequencies["currentfreq"] != expected_emc_frequency
        or emc_frequencies.get("freqoverride") != 1
    ):
        raise RuntimeError(f"EMC clocks are not locked at maximum: {emc_frequencies}")
    cpu_roots = sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq"))
    cpu_frequencies = {
        path.parent.name: {
            "min": _frequency(path / "scaling_min_freq"),
            "max": _frequency(path / "scaling_max_freq"),
            "current": _frequency(path / "scaling_cur_freq"),
            "hardware_max": _frequency(path / "cpuinfo_max_freq"),
        }
        for path in cpu_roots
    }
    if not cpu_frequencies or any(len(set(values.values())) != 1 for values in cpu_frequencies.values()):
        raise RuntimeError("CPU clocks are not locked at maximum")
    return {
        "hostname": hostname,
        "platform_model": model,
        "cuda_device_name": cuda_name,
        "nvpmodel": power_output,
        "jetson_clocks": clock_output,
        "gpu_frequency_hz": gpu_frequencies,
        "emc_frequency_hz": emc_frequencies,
        "cpu_frequency_khz": cpu_frequencies,
    }


def _energy(
    config: dict[str, Any],
    entry: dict[str, Any] | None,
    system: dict[str, Any],
    encoder_size: str,
    execution: str,
) -> tuple[float | None, dict[str, Any] | None]:
    if entry is None or not any(entry.values()):
        return None, None
    path_value = entry.get("path")
    expected_digest = entry.get("sha256")
    if not path_value or not expected_digest:
        raise ValueError("energy input requires path and sha256")
    path = _root(config, str(path_value))
    actual_digest = file_digest(path)
    if actual_digest != expected_digest:
        raise ValueError(f"energy trace SHA-256 differs from the configured input: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected_metadata = {
        "device": system["device_label"],
        "power_mode": system["power_mode"],
        "clock_policy": system["clock_policy"],
        "encoder_size": encoder_size,
        "execution": execution,
        "rail": system["energy_rail"],
    }
    values = []
    for row in rows:
        if any(row[key] != expected for key, expected in expected_metadata.items()):
            raise ValueError(f"energy trace metadata differs from the measured cell: {path}")
        idle_mw = float(row["idle_total_mw"])
        active_mw = float(row["mean_active_total_mw"])
        window_s = float(row["window_s"])
        frames = int(row["frames"])
        numeric = (idle_mw, active_mw, window_s, float(frames))
        if (
            not all(np.isfinite(value) for value in numeric)
            or idle_mw < 0.0
            or active_mw < idle_mw
            or window_s <= 0.0
            or frames <= 0
        ):
            raise ValueError(f"energy trace contains an invalid rail window: {path}")
        values.append((active_mw - idle_mw) / 1000.0 * window_s / frames)
    if not values:
        raise ValueError(f"energy trace contains no rail windows: {path}")
    return statistics.median(values), {
        "path": str(path),
        "sha256": actual_digest,
        "windows": len(values),
        "rail": system["energy_rail"],
        "idle_subtracted": True,
    }


def _retained_entropy_coders(
    config: dict[str, Any],
    encoder_size: str,
) -> tuple[dict[str, Any], dict[str, str]]:
    from compressai.ans import RansEncoder

    system = config["system"]
    if encoder_size != "full":
        raise ValueError(f"retained paper entropy tables are unavailable for encoder size {encoder_size}")
    path = _root(config, system["entropy_tables"])
    digest = file_digest(path)
    if digest != system["entropy_tables_sha256"]:
        raise ValueError("retained system entropy tables differ from the paper source")
    package = importlib.import_module("ranskit")
    with np.load(path, allow_pickle=False) as data:
        source_digest = str(data["source_sha256"].item())
        if source_digest != system["entropy_dump_sha256"]:
            raise ValueError("retained system entropy-table source identity differs")
        coders = {}
        tables = {}
        for tag, prefix in ((Z_TAG, "hyper"), (Y_TAG, "main")):
            cdf = native_int32(data[f"{prefix}_cdf"])
            lengths = native_int32(data[f"{prefix}_lengths"]).reshape(-1)
            offsets = native_int32(data[f"{prefix}_offsets"]).reshape(-1)
            table = package.CdfTable(cdf, lengths, offsets)
            coders[tag] = {
                "table": table,
                "coder": package.IndexedRansCoder(table),
                "cdf": cdf,
                "lengths": lengths,
                "offsets": offsets,
            }
            tables[tag] = (cdf, lengths, offsets)
        probes = (
            (Z_TAG, "hyper"),
            (Y_TAG, "main_anchor"),
            (Y_TAG, "main_non_anchor"),
        )
        for tag, name in probes:
            symbols = native_int32(data[f"probe_{name}_symbols"]).reshape(-1)
            indexes = native_int32(data[f"probe_{name}_indexes"]).reshape(-1)
            expected = np.ascontiguousarray(data[f"probe_{name}_payload"], dtype=np.uint8).tobytes()
            candidate = bytes(coders[tag]["coder"].encode(symbols, indexes))
            cdf, lengths, offsets = tables[tag]
            oracle = bytes(
                RansEncoder().encode_with_indexes(
                    symbols.tolist(),
                    indexes.tolist(),
                    cdf.tolist(),
                    lengths.tolist(),
                    offsets.tolist(),
                )
            )
            if candidate != expected or oracle != expected:
                raise RuntimeError(f"retained entropy coder differs from the paper oracle: {name}")
            decoded = native_int32(coders[tag]["coder"].decode(candidate, indexes)).reshape(-1)
            if not np.array_equal(decoded, symbols):
                raise RuntimeError(f"retained entropy coder round-trip failed: {name}")
    return coders, {
        "tables_sha256": digest,
        "source_dump_sha256": source_digest,
    }


def _validate_retained_entropy_tables(model: Any, coders: dict[str, Any]) -> None:
    hyper, _checkerboard, gaussian = _submodules(model)
    entropy_models = {
        Z_TAG: hyper.entropy_bottleneck,
        Y_TAG: gaussian.gaussian_conditional,
    }
    for tag, entropy_model in entropy_models.items():
        actual = {
            "cdf": native_int32(entropy_model._quantized_cdf),
            "lengths": native_int32(entropy_model._cdf_length).reshape(-1),
            "offsets": native_int32(entropy_model._offset).reshape(-1),
        }
        for field, value in actual.items():
            if not np.array_equal(value, coders[tag][field]):
                raise RuntimeError(f"live {tag} {field} differs from the retained paper tables")


def _system_model(
    config: dict[str, Any],
    encoder_size: str,
    device: str,
) -> tuple[Any, str, str]:
    model_config = deepcopy(config)
    model_config["model"].update(ENCODER_PRESETS[encoder_size])
    model_config["model"]["encoder_size"] = encoder_size
    checkpoint_value = model_config["model"].get("checkpoint")
    if not checkpoint_value:
        raise ValueError("model.checkpoint is required for the paper system measurement")
    checkpoint = _root(config, checkpoint_value)
    checkpoint_digest = file_digest(checkpoint, config["system"]["checkpoint_hash_algorithm"])
    if checkpoint_digest != config["system"]["checkpoint_digest"]:
        raise ValueError("system checkpoint identity differs from the paper")
    model: Any = build_codec(model_config).to(device).eval()
    model.update(force=True)
    prepare_entropy_backend(model)
    return model, _model_digest(model), checkpoint_digest


def _correctness_gate(
    model: Any,
    tile: SensorTile,
    retained_coders: dict[str, Any],
    device: str,
    channels_last: bool,
    cuda_graph: bool,
    replay_checks: int,
) -> None:
    import torch

    pipeline = EncodePipeline(model, device, "fp32", retained_coders)
    device_value = pipeline.device_value(tile.load())
    reference = pipeline.symbols(device_value)
    reference_bytes = pipeline.encode(pipeline.host(reference))
    with torch.no_grad():
        production_bytes = _production_bytes(model.compress(device_value))
    if reference_bytes != production_bytes:
        raise RuntimeError("FP32 system reference differs from production model.compress")
    fast = FastSymbols(pipeline, channels_last)
    candidate = fast.symbols(device_value)
    if not _equal(reference, candidate):
        raise RuntimeError("FP32 optimized symbols or indexes differ from production")
    optimized: Any = fast
    if cuda_graph:
        optimized = GraphedSymbols(fast, device_value)
    for _ in range(replay_checks):
        if not _equal(candidate, optimized.symbols(device_value)):
            raise RuntimeError("FP32 optimized replay is not deterministic")
    candidate_bytes = pipeline.encode(pipeline.host(candidate))
    if candidate_bytes != production_bytes:
        raise RuntimeError("FP32 optimized bytes differ from production model.compress")


def _system_input(config: dict[str, Any]) -> tuple[SensorTile, str, str]:
    system = config["system"]
    data = config["data"]
    dataset = AllClearDataset(
        root=_root(config, data["root"]),
        split=data["valprop"]["source_split"],
        image_size=int(data["image_size"]),
        crop=data["eval_crop"],
        rgb_bands=tuple(data["rgb_bands"]),
        detector_bands=tuple(data["detector_bands"]),
        cloud_mask_band=int(data["cloud_mask_band"]),
        reflectance_scale=float(data["reflectance_scale"]),
    )
    indexes = valprop_indexes(dataset, data["valprop"])
    sample = dataset[indexes[int(system["input_index"])]]
    if sample["path"] != system["input_path"]:
        raise ValueError("system input path differs from the paper calibration frame")
    tile = SensorTile(sample["rgb"], int(system["image_size"]), int(system["tile_margin"]))
    digest = hashlib.sha256(np.ascontiguousarray(tile.raw).tobytes()).hexdigest()
    if digest != system["input_sha256"]:
        raise ValueError("system input bytes differ from the paper calibration frame")
    return tile, str(sample["path"]), digest


def measure_system(config: dict[str, Any]) -> dict[str, Any]:
    import torch

    system = config["system"]
    device = config["runtime"]["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    precision = str(system["precision"])
    if precision not in {"fp16", "fp32"}:
        raise ValueError(f"unsupported system precision: {precision}")
    if precision == "fp16" and (not str(device).startswith("cuda") or not torch.cuda.is_available()):
        raise ValueError("FP16 system measurement requires CUDA")
    if int(system["batch_size"]) != 1:
        raise ValueError("system measurement currently supports batch size one")
    if bool(system["tensorrt"]):
        raise ValueError("TensorRT is outside the paper measurement path")
    if system["model_source"] != "checkpoint":
        raise ValueError("paper system timing requires the registered checkpoint")
    if system["input_source"] != "allclear_valprop":
        raise ValueError("paper system timing requires the registered AllClear frame")
    if system["clock_policy"] != "max":
        raise ValueError("paper primary system measurement requires locked maximum clocks")
    replay_checks = int(system["replay_checks"])
    if replay_checks < 2:
        raise ValueError("system.replay_checks must be at least two")
    hardware = _hardware_attestation(system, str(device), torch)
    tile, image_id, input_sha256 = _system_input(config)
    checkpoint_seed = int(system["checkpoint_seed"])
    rows: list[dict[str, Any]] = []
    for encoder_size in system["encoder_sizes"]:
        retained_coders, entropy_provenance = _retained_entropy_coders(config, encoder_size)
        correctness_model, correctness_digest, checkpoint_digest = _system_model(config, encoder_size, str(device))
        _validate_retained_entropy_tables(correctness_model, retained_coders)
        _correctness_gate(
            correctness_model,
            tile,
            retained_coders,
            str(device),
            bool(system["channels_last"]),
            bool(system["cuda_graph"]),
            replay_checks,
        )
        del correctness_model
        torch.cuda.empty_cache()
        model, model_digest, repeated_checkpoint_digest = _system_model(config, encoder_size, str(device))
        if model_digest != correctness_digest:
            raise RuntimeError(f"checkpoint load is not reproducible for {encoder_size}")
        if repeated_checkpoint_digest != checkpoint_digest:
            raise RuntimeError("checkpoint identity changed during system measurement")
        _validate_retained_entropy_tables(model, retained_coders)
        if precision == "fp16":
            model.half()
        pipeline = EncodePipeline(model, str(device), precision, retained_coders)
        device_value = pipeline.device_value(tile.load())
        reference = pipeline.symbols(device_value)

        def baseline_run() -> list[bytes]:
            return pipeline.run(tile.load())

        baseline_bytes = baseline_run()
        before = _timings(
            baseline_run,
            int(system["warmup"]),
            int(system["iterations"]),
            str(device).startswith("cuda"),
        )
        fast = FastSymbols(pipeline, bool(system["channels_last"]))
        candidate = fast.symbols(device_value)
        if not _equal(reference, candidate):
            raise RuntimeError(f"optimized symbol/index gate failed for {encoder_size}")
        optimized: Any = fast
        if bool(system["cuda_graph"]):
            optimized = GraphedSymbols(fast, device_value)
        for _ in range(replay_checks):
            if not _equal(candidate, optimized.symbols(device_value)):
                raise RuntimeError(f"FP16 optimized replay gate failed for {encoder_size}")

        def optimized_run() -> list[bytes]:
            current = pipeline.device_value(tile.load())
            return pipeline.encode(pipeline.host(optimized.symbols(current)))

        optimized_bytes = optimized_run()
        if baseline_bytes != optimized_bytes:
            raise RuntimeError(f"optimized byte gate failed for {encoder_size}")
        after = _timings(
            optimized_run,
            int(system["warmup"]),
            int(system["iterations"]),
            str(device).startswith("cuda"),
        )
        energy_values = system["energy_csv"][encoder_size]
        energy_before, energy_before_input = _energy(
            config,
            energy_values.get("before"),
            system,
            encoder_size,
            "reference",
        )
        energy_after, energy_after_input = _energy(
            config,
            energy_values.get("after"),
            system,
            encoder_size,
            "optimized",
        )
        energy_reduction = None
        if energy_before is not None and energy_after is not None:
            if energy_before == 0.0:
                raise ValueError("reference energy must be positive")
            energy_reduction = 100.0 * (1.0 - energy_after / energy_before)
        quantile = float(system["quantile"])
        interpolation = str(system["interpolation"])
        if interpolation != "linear":
            raise ValueError("paper system measurement requires linear quantile interpolation")
        p99_before = float(np.quantile(before, quantile, method="linear"))
        p99_after = float(np.quantile(after, quantile, method="linear"))
        deadline = float(system["deadline_ms"])
        rows.append(
            {
                "encoder_size": encoder_size,
                "entropy_backend": model._entropy_backend,
                "precision": precision,
                "batch_size": int(system["batch_size"]),
                "latency_before_ms": statistics.median(before),
                "latency_after_ms": statistics.median(after),
                "p99_before_ms": p99_before,
                "p99_after_ms": p99_after,
                "p99_margin_before_ms": deadline - p99_before,
                "p99_margin_after_ms": deadline - p99_after,
                "p99_reduction_pct": 100.0 * (1.0 - p99_after / p99_before),
                "meets_deadline_before": p99_before <= deadline,
                "meets_deadline_after": p99_after <= deadline,
                "real_bytes": sum(len(value) for value in optimized_bytes),
                "energy_j_before": energy_before,
                "energy_j_after": energy_after,
                "energy_reduction_pct": energy_reduction,
                "energy_input_before": energy_before_input,
                "energy_input_after": energy_after_input,
                "model_source": system["model_source"],
                "checkpoint_seed": checkpoint_seed,
                "checkpoint_digest": checkpoint_digest,
                "model_state_sha256": model_digest,
                "entropy_tables_sha256": entropy_provenance["tables_sha256"],
                "entropy_dump_sha256": entropy_provenance["source_dump_sha256"],
                "symbol_index_equal": True,
                "bitstream_equal": True,
                "fp32_production_equal": True,
                "retained_oracle_equal": True,
                "retained_roundtrip_equal": True,
                "fp16_replay_checks": replay_checks,
            }
        )
    primary_rows = [row for row in rows if row["encoder_size"] == system["primary_encoder"]]
    if len(primary_rows) != 1:
        raise ValueError("system.primary_encoder must select one measured encoder")
    primary = primary_rows[0]
    if primary["energy_j_before"] is None or primary["energy_j_after"] is None:
        raise ValueError("primary fused evidence requires before and after energy inputs")
    primary_before_input = primary["energy_input_before"]
    primary_after_input = primary["energy_input_after"]
    if primary_before_input is None or primary_after_input is None:
        raise ValueError("primary fused evidence requires verified energy provenance")
    fused_row = {
        "device": system["device_label"],
        "power_mode": system["power_mode"],
        "encoder_size": primary["encoder_size"],
        "precision": precision,
        "batch_size": int(system["batch_size"]),
        "clock_policy": system["clock_policy"],
        "tensorrt": str(bool(system["tensorrt"])).lower(),
        "warmups": int(system["warmup"]),
        "n_calls": int(system["iterations"]),
        "quantile": float(system["quantile"]),
        "interpolation": system["interpolation"],
        "target_ms": float(system["deadline_ms"]),
        "p99_before_ms": primary["p99_before_ms"],
        "p99_after_ms": primary["p99_after_ms"],
        "margin_before_ms": primary["p99_margin_before_ms"],
        "margin_after_ms": primary["p99_margin_after_ms"],
        "latency_reduction_pct": primary["p99_reduction_pct"],
        "j_per_frame_before": primary["energy_j_before"],
        "j_per_frame_after": primary["energy_j_after"],
        "energy_reduction_pct": primary["energy_reduction_pct"],
        "hostname": hardware["hostname"],
        "platform_model": hardware["platform_model"],
        "cuda_device_name": hardware["cuda_device_name"],
        "model_source": primary["model_source"],
        "checkpoint_seed": primary["checkpoint_seed"],
        "checkpoint_digest": primary["checkpoint_digest"],
        "model_state_sha256": primary["model_state_sha256"],
        "input_sha256": input_sha256,
        "entropy_tables_sha256": primary["entropy_tables_sha256"],
        "entropy_dump_sha256": primary["entropy_dump_sha256"],
        "energy_before_sha256": primary_before_input["sha256"],
        "energy_after_sha256": primary_after_input["sha256"],
    }
    result = {
        "input_image_id": image_id,
        "device": system["device_label"],
        "runtime_device": str(device),
        "power_mode": system["power_mode"],
        "clock_policy": system["clock_policy"],
        "precision": precision,
        "batch_size": int(system["batch_size"]),
        "tensorrt": bool(system["tensorrt"]),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "entropy_backend": config["model"]["entropy_backend"],
        "model_source": system["model_source"],
        "checkpoint_seed": checkpoint_seed,
        "checkpoint_digest": primary["checkpoint_digest"],
        "input_sha256": input_sha256,
        "entropy_tables": {
            "tables_sha256": primary["entropy_tables_sha256"],
            "source_dump_sha256": primary["entropy_dump_sha256"],
        },
        "hardware_attestation": hardware,
        "rows": rows,
    }
    output = _root(config, system["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    fused_output = _root(config, system["fused_output"])
    fused_output.parent.mkdir(parents=True, exist_ok=True)
    with fused_output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fused_row))
        writer.writeheader()
        writer.writerow(fused_row)
    return result
