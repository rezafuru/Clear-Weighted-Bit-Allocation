import importlib
import time
from typing import Any
from weakref import WeakKeyDictionary

import numpy as np

ENTROPY_BACKENDS = ("ranskit", "ranskit_compat", "compressai")
_PREPARED_ENTROPY: WeakKeyDictionary[Any, tuple[Any, Any]] = WeakKeyDictionary()
_COMPATIBILITY_CODERS: WeakKeyDictionary[Any, Any] = WeakKeyDictionary()


def native_int32(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
        if str(value.device) != "cpu":
            value = value.to(device="cpu")
        value = value.numpy()
    array = np.asarray(value, dtype=np.dtype("=i4"))
    return np.ascontiguousarray(array)


class RansKitCompatibilityCoder:
    def __init__(self) -> None:
        try:
            package = importlib.import_module("ranskit")
            encoder_type = package.RansEncoder
            decoder_type = package.RansDecoder
        except (ImportError, OSError, AttributeError) as error:
            raise RuntimeError("RANSKit is required for entropy backend ranskit_compat") from error
        self._encoder = encoder_type()
        self._decoder = decoder_type()

    def encode_with_indexes(
        self,
        symbols: Any,
        indexes: Any,
        cdf: Any,
        cdf_lengths: Any,
        offsets: Any,
    ) -> bytes:
        return bytes(self._encoder.encode_with_indexes(symbols, indexes, cdf, cdf_lengths, offsets))

    def decode_with_indexes(
        self,
        payload: bytes,
        indexes: Any,
        cdf: Any,
        cdf_lengths: Any,
        offsets: Any,
    ) -> list[int]:
        return self._decoder.decode_with_indexes(payload, indexes, cdf, cdf_lengths, offsets)


def _entropy_models(model: Any) -> list[Any]:
    from compressai.entropy_models import EntropyModel

    return [module for module in model.modules() if isinstance(module, EntropyModel)]


def _configure_modules(modules: list[Any]) -> None:
    for module in modules:
        if bool(getattr(module, "_clear_weighted_entropy_configured", False)):
            continue
        for name in ("compress", "decompress"):
            if name in module.__dict__:
                raise ValueError(f"per-instance entropy model {name} overrides are unsupported")
    for module in modules:
        module._clear_weighted_entropy_configured = True


def configure_entropy_backend(model: Any, backend: str) -> None:
    if backend not in ENTROPY_BACKENDS:
        choices = ", ".join(ENTROPY_BACKENDS)
        raise ValueError(f"unsupported entropy backend {backend!r}; choose from {choices}")
    _configure_modules(_entropy_models(model))
    model._entropy_backend = backend


def prepared_entropy_coder(module: Any) -> Any:
    prepared = _PREPARED_ENTROPY.get(module)
    if prepared is None:
        raise RuntimeError("RANSKit tables have not been prepared")
    return prepared[1]


def compatibility_entropy_coder(module: Any) -> Any:
    coder = _COMPATIBILITY_CODERS.get(module)
    if coder is None:
        coder = RansKitCompatibilityCoder()
        _COMPATIBILITY_CODERS[module] = coder
    return coder


def _backend_compress(
    module: Any,
    inputs: Any,
    indexes: Any,
    means: Any = None,
    prepared: bool = True,
) -> list[bytes]:
    symbols = module.quantize(inputs, "symbols", means)
    if len(inputs.size()) < 2:
        raise ValueError("Invalid `inputs` size. Expected a tensor with at least 2 dimensions.")
    if inputs.size() != indexes.size():
        raise ValueError("`inputs` and `indexes` should have the same size.")
    module._check_cdf_size()
    module._check_cdf_length()
    module._check_offsets_size()
    coder = prepared_entropy_coder(module) if prepared else compatibility_entropy_coder(module)
    cdf = None
    cdf_lengths = None
    offsets = None
    if not prepared:
        cdf = native_int32(module._quantized_cdf).tolist()
        cdf_lengths = native_int32(module._cdf_length).reshape(-1).tolist()
        offsets = native_int32(module._offset).reshape(-1).tolist()
    strings = []
    for index in range(symbols.size(0)):
        symbol_array = native_int32(symbols[index]).reshape(-1)
        index_array = native_int32(indexes[index]).reshape(-1)
        if prepared:
            payload = coder.encode(symbol_array, index_array)
        else:
            payload = coder.encode_with_indexes(
                symbol_array.tolist(),
                index_array.tolist(),
                cdf,
                cdf_lengths,
                offsets,
            )
        strings.append(bytes(payload))
    return strings


def _backend_decompress(
    module: Any,
    strings: Any,
    indexes: Any,
    dtype: Any,
    means: Any = None,
    prepared: bool = True,
) -> Any:
    import torch

    if not isinstance(strings, list | tuple):
        raise ValueError("Invalid `strings` parameter type.")
    if len(strings) != indexes.size(0):
        raise ValueError("Invalid strings or indexes parameters")
    if len(indexes.size()) < 2:
        raise ValueError("Invalid `indexes` size. Expected a tensor with at least 2 dimensions.")
    module._check_cdf_size()
    module._check_cdf_length()
    module._check_offsets_size()
    if means is not None:
        if means.size()[:2] != indexes.size()[:2]:
            raise ValueError("Invalid means or indexes parameters")
        if means.size() != indexes.size():
            for dimension in range(2, len(indexes.size())):
                if means.size(dimension) != 1:
                    raise ValueError("Invalid means parameters")
    coder = prepared_entropy_coder(module) if prepared else compatibility_entropy_coder(module)
    cdf = None
    cdf_lengths = None
    offsets = None
    if not prepared:
        cdf = native_int32(module._quantized_cdf).tolist()
        cdf_lengths = native_int32(module._cdf_length).reshape(-1).tolist()
        offsets = native_int32(module._offset).reshape(-1).tolist()
    outputs = module._quantized_cdf.new_empty(indexes.size())
    for index, payload in enumerate(strings):
        index_array = native_int32(indexes[index]).reshape(-1)
        if prepared:
            decoded = coder.decode(payload, index_array)
        else:
            decoded = coder.decode_with_indexes(
                payload,
                index_array.tolist(),
                cdf,
                cdf_lengths,
                offsets,
            )
        decoded = native_int32(decoded).reshape(outputs[index].shape)
        outputs[index] = torch.from_numpy(decoded).to(device=outputs.device, dtype=outputs.dtype)
    return module.dequantize(outputs, means, dtype)


class _EntropyModelCompress:
    def __init__(self, module: Any, prepared: bool) -> None:
        self.module = module
        self.prepared = prepared

    def __call__(
        self,
        inputs: Any,
        indexes: Any,
        means: Any = None,
    ) -> list[bytes]:
        return _backend_compress(self.module, inputs, indexes, means, self.prepared)


class _EntropyModelDecompress:
    def __init__(self, module: Any, prepared: bool) -> None:
        self.module = module
        self.prepared = prepared

    def __call__(
        self,
        strings: Any,
        indexes: Any,
        dtype: Any = None,
        means: Any = None,
    ) -> Any:
        if dtype is None:
            import torch

            dtype = torch.float
        return _backend_decompress(self.module, strings, indexes, dtype, means, self.prepared)


class _EntropyBottleneckCompress:
    def __init__(self, module: Any, prepared: bool) -> None:
        self.module = module
        self.prepared = prepared

    def __call__(self, x: Any) -> list[bytes]:
        indexes = self.module._build_indexes(x.size())
        medians = self.module._get_medians().detach()
        spatial_dimensions = len(x.size()) - 2
        medians = self.module._extend_ndims(medians, spatial_dimensions)
        medians = medians.expand(x.size(0), *([-1] * (spatial_dimensions + 1)))
        return _backend_compress(self.module, x, indexes, medians, self.prepared)


class _EntropyBottleneckDecompress:
    def __init__(self, module: Any, prepared: bool) -> None:
        self.module = module
        self.prepared = prepared

    def __call__(self, strings: Any, size: Any) -> Any:
        output_size = (len(strings), self.module._quantized_cdf.size(0), *size)
        indexes = self.module._build_indexes(output_size).to(self.module._quantized_cdf.device)
        medians = self.module._extend_ndims(self.module._get_medians().detach(), len(size))
        medians = medians.expand(len(strings), *([-1] * (len(size) + 1)))
        return _backend_decompress(
            self.module,
            strings,
            indexes,
            medians.dtype,
            medians,
            self.prepared,
        )


def _validate_restoreable(module: Any) -> None:
    method_types = (
        _EntropyModelCompress,
        _EntropyModelDecompress,
        _EntropyBottleneckCompress,
        _EntropyBottleneckDecompress,
    )
    for name in ("compress", "decompress"):
        method = module.__dict__.get(name)
        if method is None:
            continue
        if not isinstance(method, method_types):
            raise RuntimeError(f"entropy model {name} changed after backend configuration")


def _backend_methods(module: Any, backend: str) -> tuple[Any, Any]:
    from compressai.entropy_models import EntropyBottleneck

    if backend == "compressai":
        return None, None
    prepared = backend == "ranskit"
    if isinstance(module, EntropyBottleneck):
        return _EntropyBottleneckCompress(module, prepared), _EntropyBottleneckDecompress(module, prepared)
    return _EntropyModelCompress(module, prepared), _EntropyModelDecompress(module, prepared)


def _install_backend_methods(staged: list[tuple[Any, Any, Any]]) -> None:
    for module, compress, decompress in staged:
        module.__dict__.pop("compress", None)
        module.__dict__.pop("decompress", None)
        if compress is not None:
            module.__dict__["compress"] = compress
            module.__dict__["decompress"] = decompress


def select_entropy_backend(model: Any, backend: str) -> None:
    if backend not in ENTROPY_BACKENDS:
        choices = ", ".join(ENTROPY_BACKENDS)
        raise ValueError(f"unsupported entropy backend {backend!r}; choose from {choices}")
    modules = _entropy_models(model)
    _configure_modules(modules)
    for module in modules:
        _validate_restoreable(module)
    if backend == "ranskit":
        for module in modules:
            prepared_entropy_coder(module)
    elif backend == "ranskit_compat":
        for module in modules:
            compatibility_entropy_coder(module)
    staged = [(module, *_backend_methods(module, backend)) for module in modules]
    _install_backend_methods(staged)
    model._entropy_backend = backend


def prepare_entropy_backend(model: Any) -> dict[str, Any]:
    try:
        package = importlib.import_module("ranskit")
        table_type = package.CdfTable
        coder_type = package.IndexedRansCoder
    except (ImportError, OSError, AttributeError) as error:
        raise RuntimeError("RANSKit is required to prepare entropy tables") from error
    backend = getattr(model, "_entropy_backend", None)
    if backend not in ENTROPY_BACKENDS:
        raise RuntimeError("entropy backend has not been configured")
    modules = _entropy_models(model)
    _configure_modules(modules)
    for module in modules:
        _validate_restoreable(module)
    if backend == "ranskit_compat":
        for module in modules:
            compatibility_entropy_coder(module)
    staged_methods = [(module, *_backend_methods(module, backend)) for module in modules]
    start = time.perf_counter_ns()
    prepared = []
    for module in modules:
        table = table_type(
            native_int32(module._quantized_cdf),
            native_int32(module._cdf_length).reshape(-1),
            native_int32(module._offset).reshape(-1),
        )
        prepared.append((module, table, coder_type(table)))
    previous = [
        (
            module,
            module in _PREPARED_ENTROPY,
            _PREPARED_ENTROPY.get(module),
        )
        for module in modules
    ]
    try:
        for module, table, coder in prepared:
            _PREPARED_ENTROPY[module] = (table, coder)
    except BaseException:
        for module, existed, value in previous:
            if not existed:
                _PREPARED_ENTROPY.pop(module, None)
            else:
                assert value is not None
                _PREPARED_ENTROPY[module] = value
        raise
    duration_ms = (time.perf_counter_ns() - start) / 1.0e6
    _install_backend_methods(staged_methods)
    model._entropy_table_preparation = {
        "backend": "ranskit",
        "count": len(modules),
        "duration_ms": duration_ms,
    }
    return dict(model._entropy_table_preparation)
