import hashlib
import importlib.metadata
import json
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from clear_weighted_codec.codec import build_codec
from clear_weighted_codec.config import resolve_path
from clear_weighted_codec.entropy import ENTROPY_BACKENDS, select_entropy_backend
from clear_weighted_codec.evaluation import prepare_entropy


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return f"sha256:{digest.hexdigest()}"


def _version(distribution: str) -> str:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _vcs_source(distribution: str) -> dict[str, str] | None:
    try:
        metadata = importlib.metadata.distribution(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None
    value = metadata.read_text("direct_url.json")
    if value is None:
        return None
    try:
        direct_url = json.loads(value)
    except json.JSONDecodeError:
        return None
    vcs = direct_url.get("vcs_info")
    if not isinstance(vcs, dict) or not isinstance(direct_url.get("url"), str):
        return None
    source = {
        "repository": direct_url["url"],
        "vcs": str(vcs.get("vcs", "")),
        "commit": str(vcs.get("commit_id", "")),
    }
    requested_revision = vcs.get("requested_revision")
    if requested_revision is not None:
        source["requested_revision"] = str(requested_revision)
    return source


def _device(requested: str, torch: Any) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


def _synchronize(torch: Any, device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)


def _timings(function: Any, warmup: int, iterations: int, torch: Any, device: str) -> dict[str, float]:
    for _ in range(warmup):
        function()
    _synchronize(torch, device)
    values = []
    for _ in range(iterations):
        _synchronize(torch, device)
        start = time.perf_counter_ns()
        function()
        _synchronize(torch, device)
        values.append((time.perf_counter_ns() - start) / 1.0e6)
    return {
        "median_ms": statistics.median(values),
        "p99_ms": float(np.quantile(values, 0.99)),
    }


def _stream_structure(value: Any) -> Any:
    if isinstance(value, bytes | bytearray):
        return "bytes"
    if isinstance(value, list):
        return [_stream_structure(child) for child in value]
    if isinstance(value, tuple):
        return {"tuple": [_stream_structure(child) for child in value]}
    if isinstance(value, dict):
        return {key: _stream_structure(child) for key, child in value.items()}
    raise TypeError(f"unsupported stream value: {type(value)!r}")


def _metadata(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _metadata(child) for key, child in value.items()}
    if isinstance(value, list):
        return [_metadata(child) for child in value]
    if isinstance(value, tuple):
        return {"tuple": [_metadata(child) for child in value]}
    if isinstance(value, str | int | float | bool) or value is None:
        return value
    raise TypeError(f"unsupported encoded shape metadata: {type(value)!r}")


def _streams(value: Any, path: str = "strings") -> list[dict[str, Any]]:
    if isinstance(value, bytes | bytearray):
        return [{"path": path, "bytes": len(value)}]
    if isinstance(value, list | tuple):
        result = []
        for index, child in enumerate(value):
            result.extend(_streams(child, f"{path}[{index}]"))
        return result
    if isinstance(value, dict):
        result = []
        for key, child in value.items():
            result.extend(_streams(child, f"{path}.{key}"))
        return result
    raise TypeError(f"unsupported stream value: {type(value)!r}")


def _same_streams(left: Any, right: Any) -> bool:
    if isinstance(left, bytes | bytearray) and isinstance(right, bytes | bytearray):
        return bytes(left) == bytes(right)
    if type(left) is not type(right):
        return False
    if isinstance(left, list | tuple):
        return len(left) == len(right) and all(_same_streams(a, b) for a, b in zip(left, right))
    if isinstance(left, dict):
        return list(left) == list(right) and all(_same_streams(left[key], right[key]) for key in left)
    return False


def _shape(value: Any) -> list[int]:
    return [int(dimension) for dimension in value.shape]


def compare_entropy(config: dict[str, Any]) -> dict[str, Any]:
    import torch

    checkpoint_value = config["model"].get("checkpoint")
    if not checkpoint_value:
        raise ValueError("model.checkpoint is required for entropy comparison")
    comparison = config["comparison"]
    checkpoint = resolve_path(config, checkpoint_value).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {checkpoint}")
    input_shape = tuple(int(value) for value in comparison.get("input_shape", [1, 3, 256, 256]))
    if len(input_shape) != 4 or input_shape[0] < 1 or input_shape[1] != 3 or min(input_shape) < 1:
        raise ValueError("comparison.input_shape must be positive NCHW with three channels")
    warmup = int(comparison.get("warmup", 5))
    iterations = int(comparison.get("iterations", 20))
    if warmup < 0 or iterations < 1:
        raise ValueError("comparison warmup must be nonnegative and iterations must be positive")
    seed = int(comparison.get("seed", 42))
    device = _device(str(config["runtime"]["device"]), torch)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    value = torch.rand(input_shape, generator=generator, dtype=torch.float32).to(device)
    model: Any = build_codec(config)
    model = model.to(device).eval()
    auxiliary_loss = prepare_entropy(model)
    table_preparation = dict(model._entropy_table_preparation)
    results: dict[str, dict[str, Any]] = {}
    compressed_values = {}
    reconstructions = {}
    with torch.no_grad():
        for backend in ("compressai", "ranskit_compat", "ranskit"):
            select_entropy_backend(model, backend)
            compressed = model.compress(value)
            reconstruction = model.decompress(compressed["strings"], compressed["shape"])["x_hat"]
            compressed_values[backend] = compressed
            reconstructions[backend] = reconstruction
            stream_rows = _streams(compressed["strings"])
            results[backend] = {
                "backend": backend,
                "stream_structure": _stream_structure(compressed["strings"]),
                "streams": stream_rows,
                "total_bytes": sum(int(row["bytes"]) for row in stream_rows),
                "encoded_shape": _metadata(compressed["shape"]),
                "timing": {
                    "compress": _timings(
                        lambda: model.compress(value),
                        warmup,
                        iterations,
                        torch,
                        device,
                    ),
                    "decompress": _timings(
                        lambda: model.decompress(compressed["strings"], compressed["shape"]),
                        warmup,
                        iterations,
                        torch,
                        device,
                    ),
                },
            }
    reference_streams = compressed_values["compressai"]["strings"]
    reference_reconstruction = reconstructions["compressai"]
    reference_structure = results["compressai"]["stream_structure"]
    reference_stream_bytes = [row["bytes"] for row in results["compressai"]["streams"]]
    reference_shape = compressed_values["compressai"]["shape"]
    for backend in ("compressai", "ranskit_compat", "ranskit"):
        result = results[backend]
        reconstruction = reconstructions[backend]
        shape_equal = reconstruction.shape == reference_reconstruction.shape
        if shape_equal:
            difference = torch.abs(reconstruction - reference_reconstruction)
            reconstruction_equal = bool(torch.equal(reconstruction, reference_reconstruction))
            maximum_error = float(difference.max()) if difference.numel() else 0.0
        else:
            reconstruction_equal = False
            maximum_error = None
        result["stream_structure_equal_to_compressai"] = result["stream_structure"] == reference_structure
        result["byte_count_equal_to_compressai"] = [row["bytes"] for row in result["streams"]] == reference_stream_bytes
        result["encoded_shape_equal_to_compressai"] = compressed_values[backend]["shape"] == reference_shape
        result["bitstream_equal_to_compressai"] = _same_streams(
            compressed_values[backend]["strings"],
            reference_streams,
        )
        result["decoded_shape"] = _shape(reconstruction)
        result["decoded_shape_equal_to_compressai"] = shape_equal
        result["reconstruction_equal_to_compressai"] = reconstruction_equal
        result["max_absolute_error_to_compressai"] = maximum_error
        for operation in ("compress", "decompress"):
            reference_median = results["compressai"]["timing"][operation]["median_ms"]
            reference_p99 = results["compressai"]["timing"][operation]["p99_ms"]
            result["timing"][operation]["median_ratio_to_compressai"] = (
                result["timing"][operation]["median_ms"] / reference_median if reference_median else None
            )
            result["timing"][operation]["p99_ratio_to_compressai"] = (
                result["timing"][operation]["p99_ms"] / reference_p99 if reference_p99 else None
            )
    parity_passed = all(
        result["stream_structure_equal_to_compressai"]
        and result["byte_count_equal_to_compressai"]
        and result["encoded_shape_equal_to_compressai"]
        and result["bitstream_equal_to_compressai"]
        and result["decoded_shape_equal_to_compressai"]
        and result["reconstruction_equal_to_compressai"]
        for result in results.values()
    )
    output = resolve_path(config, comparison.get("output", "runs/entropy-comparison.json")).resolve()
    report = {
        "checkpoint": {
            "path": str(checkpoint),
            "sha256": _sha256(checkpoint),
        },
        "model_family": config["model"]["family"],
        "input": {
            "seed": seed,
            "shape": list(input_shape),
        },
        "environment": {
            "device": device,
            "platform": platform.platform(),
            "python": platform.python_version(),
            "packages": {
                "clear-weighted-codec": _version("clear-weighted-codec"),
                "compressai": _version("compressai"),
                "numpy": np.__version__,
                "ranskit": _version("ranskit"),
                "torch": torch.__version__,
            },
            "ranskit_source": _vcs_source("ranskit"),
            "python_executable": sys.executable,
        },
        "measurement": {
            "warmup": warmup,
            "iterations": iterations,
            "backend_order": ["compressai", "ranskit_compat", "ranskit"],
        },
        "table_preparation": table_preparation,
        "auxiliary_loss_after_refit": auxiliary_loss,
        "backends": results,
        "parity": {
            "reference": "compressai",
            "required_backends": list(ENTROPY_BACKENDS),
            "passed": parity_passed,
        },
        "output": str(output),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if not parity_passed:
        raise RuntimeError(f"entropy backend parity failed; report written to {output}")
    return report
