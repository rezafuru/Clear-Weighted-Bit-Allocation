from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def _read(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle) or {}
    if not isinstance(value, dict):
        raise TypeError(f"configuration root must be a mapping: {path}")
    return value


def _merge(base: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in incoming.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def _set(result: dict[str, Any], path: str, value: Any) -> None:
    keys = path.split(".")
    cursor = result
    for key in keys[:-1]:
        existing = cursor.get(key)
        if not isinstance(existing, dict):
            existing = {}
            cursor[key] = existing
        cursor = existing
    cursor[keys[-1]] = value


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict[str, Any]:
    source = Path(path).resolve()
    current = _read(source)
    parent_name = current.pop("extends", None)
    result: dict[str, Any] = {}
    if parent_name:
        parent = Path(parent_name)
        if not parent.is_absolute():
            parent = source.parent / parent
        result = load_config(parent)
    result = _merge(result, current)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must use key=value: {item}")
        key, raw = item.split("=", 1)
        _set(result, key, yaml.safe_load(raw))
    result["_config_path"] = str(source)
    result["_project_root"] = str(source.parent.parent)
    return result


def resolve_path(config: dict[str, Any], value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else Path(config["_project_root"]) / path
