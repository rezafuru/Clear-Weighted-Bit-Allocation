import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def file_digest(path: str | Path, algorithm: str = "sha256") -> str:
    digest = hashlib.new(algorithm)
    with Path(path).open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def normalize_state_dict(state: Mapping[str, Any]) -> Mapping[str, Any]:
    keys = list(state)
    if keys and all(isinstance(key, str) and key.startswith("net.") for key in keys):
        return {key[4:]: value for key, value in state.items()}
    return state


def unpack_checkpoint(payload: Any) -> tuple[Mapping[str, Any], bool]:
    if not isinstance(payload, Mapping):
        raise TypeError("checkpoint must contain a state mapping")
    aux_loss_tuned = bool(payload.get("aux_loss_tuned", False))
    if "state_dict" in payload:
        state = payload["state_dict"]
    elif "model" in payload:
        state = payload["model"]
    else:
        state = payload
    if not isinstance(state, Mapping):
        raise TypeError("checkpoint state_dict must be a mapping")
    return normalize_state_dict(state), aux_loss_tuned


def load_module_checkpoint(
    module: Any,
    path: str | Path,
    device: str = "cpu",
    strict: bool = True,
) -> bool:
    import torch

    payload = torch.load(path, map_location=device, weights_only=True)
    state, aux_loss_tuned = unpack_checkpoint(payload)
    module.load_state_dict(state, strict=strict)
    module._aux_loss_tuned = aux_loss_tuned
    return aux_loss_tuned
