import argparse
import hashlib
import json
from collections.abc import Callable
from pathlib import Path

from clear_weighted_visualization import FIGURE_NAMES

Generator = Callable[[Path, Path], Path]


def _generator(name: str) -> Generator:
    if name == "deletion":
        from clear_weighted_visualization.deletion import create
    elif name == "progressive":
        from clear_weighted_visualization.network import create_progressive as create
    elif name == "dpmw":
        from clear_weighted_visualization.network import create_dpmw as create
    elif name == "dpmw-mechanism":
        from clear_weighted_visualization.network import create_dpmw_mechanism as create
    elif name == "survivor":
        from clear_weighted_visualization.system import create_survivor as create
    elif name == "energy":
        from clear_weighted_visualization.system import create_energy as create
    elif name == "rd":
        from clear_weighted_visualization.rd import create
    elif name == "maps":
        from clear_weighted_visualization.maps import create
    elif name == "per-image":
        from clear_weighted_visualization.per_image import create
    else:
        raise ValueError(f"unknown figure {name}")
    return create


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(prog="clear-figures")
    value.add_argument("--root", type=Path, required=True)
    value.add_argument("--output", type=Path)
    value.add_argument("--figure", action="append", choices=FIGURE_NAMES)
    return value


def main() -> None:
    arguments = parser().parse_args()
    root = arguments.root.resolve()
    output = (arguments.output or root / "runs" / "figures").resolve()
    selected = arguments.figure or list(FIGURE_NAMES)
    records = []
    for name in selected:
        path = _generator(name)(root, output)
        records.append(
            {
                "figure": name,
                "path": str(path),
                "sha256": _sha256(path),
            }
        )
    print(json.dumps({"figures": records}, indent=2))


if __name__ == "__main__":
    main()
