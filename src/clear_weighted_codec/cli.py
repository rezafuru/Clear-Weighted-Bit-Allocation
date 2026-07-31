import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from clear_weighted_codec.config import load_config
from clear_weighted_codec.losses import clear_weighted_distortion_numpy
from clear_weighted_codec.results import paper_summary, verify_paper_results


def _configuration(arguments: argparse.Namespace) -> dict[str, Any]:
    return load_config(arguments.config, arguments.overrides)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(root: Path) -> dict[str, Any]:
    configs = {path.name: load_config(path) for path in sorted((root / "configs").glob("*.yaml"))}
    for name in ("checkpoints.yaml", "data.yaml", "external_assets.yaml", "results.yaml"):
        load_config(root / "manifests" / name)

    manifest = load_config(root / "manifests" / "results.yaml")
    if manifest["hash_algorithm"] != "sha256":
        raise ValueError("released results must use SHA-256")
    released = {**manifest["released_tables"], **manifest["released_assets"]}
    for relative, expected in released.items():
        if _sha256(root / relative) != expected:
            raise ValueError(f"released file hash differs: {relative}")

    from clear_weighted_codec.entropy import native_int32

    integer_input = np.arange(12, dtype=np.int64).reshape(3, 4).T
    integer_output = native_int32(integer_input)
    if (
        integer_output.dtype != np.int32
        or not integer_output.dtype.isnative
        or not integer_output.flags.c_contiguous
        or not np.array_equal(integer_input, integer_output)
    ):
        raise ValueError("native int32 conversion failed")

    target = np.array([[[[0.0, 1.0], [0.0, 1.0]]]], dtype=np.float32)
    reconstruction = np.array([[[[1.0, 0.0], [0.0, 1.0]]]], dtype=np.float32)
    cloud_score = np.array([[[[0.0, 1.0], [0.5, 0.5]]]], dtype=np.float32)
    distortion = clear_weighted_distortion_numpy(reconstruction, target, cloud_score)
    if not np.isclose(distortion, 0.5):
        raise ValueError("clear-weighted distortion failed")

    from clear_weighted_codec.scheduling import Payload, schedule_dpmw

    trace = schedule_dpmw([Payload(0, 0, 2, 3, 1.0)], [5], 5)
    if trace.base_contact_by_item != {0: 0} or trace.full_contact_by_item != {0: 0}:
        raise ValueError("DPMW same-contact refinement failed")

    results = verify_paper_results(root / "results")
    return {
        "status": "verified",
        "configs": len(configs),
        "released_files": len(released),
        "paper_results": results,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="clear-codec")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in (
        "prepare-data",
        "train",
        "evaluate",
        "evaluate-sweep",
        "aggregate-rd",
        "measure-system",
        "compare-entropy",
        "train-readout",
        "evaluate-progressive",
        "network-trace",
        "network-capacity",
        "network-heldout",
        "network-references",
        "transfer",
        "analyses",
    ):
        command = subparsers.add_parser(name)
        command.add_argument("--config", required=True)
        command.add_argument("--set", dest="overrides", action="append", default=[])
    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("--root", type=Path, required=True)
    report_parser = subparsers.add_parser("report")
    report_parser.add_argument("--root", type=Path, required=True)
    return parser


def main() -> None:
    parser = _parser()
    arguments = parser.parse_args()
    if arguments.command == "verify":
        result = verify(arguments.root.resolve())
    elif arguments.command == "report":
        verify_paper_results(arguments.root / "results")
        result = paper_summary(arguments.root / "results")
    elif arguments.command == "prepare-data":
        from clear_weighted_codec.data import prepare_allclear

        result = prepare_allclear(_configuration(arguments))
    elif arguments.command == "train":
        from clear_weighted_codec.training import train

        result = train(_configuration(arguments))
    elif arguments.command == "evaluate":
        from clear_weighted_codec.evaluation import evaluate

        result = evaluate(_configuration(arguments))
    elif arguments.command == "evaluate-sweep":
        from clear_weighted_codec.evaluation import evaluate_sweep

        result = evaluate_sweep(_configuration(arguments))
    elif arguments.command == "aggregate-rd":
        from clear_weighted_codec.results import aggregate_rd

        result = aggregate_rd(_configuration(arguments))
    elif arguments.command == "compare-entropy":
        from clear_weighted_codec.comparison import compare_entropy

        result = compare_entropy(_configuration(arguments))
    elif arguments.command == "train-readout":
        from clear_weighted_codec.readout import train_readout

        result = train_readout(_configuration(arguments))
    elif arguments.command == "evaluate-progressive":
        from clear_weighted_codec.progressive_evaluation import evaluate_progressive

        result = evaluate_progressive(_configuration(arguments))
    elif arguments.command == "network-trace":
        from clear_weighted_codec.network_evaluation import run_network_trace

        result = run_network_trace(_configuration(arguments))
    elif arguments.command == "network-capacity":
        from clear_weighted_codec.network_capacity import run_capacity_grid

        result = run_capacity_grid(_configuration(arguments))
    elif arguments.command == "network-heldout":
        from clear_weighted_codec.network_heldout import run_heldout_grid

        result = run_heldout_grid(_configuration(arguments))
    elif arguments.command == "network-references":
        from clear_weighted_codec.network_references import run_reference_grid

        result = run_reference_grid(_configuration(arguments))
    elif arguments.command == "transfer":
        from clear_weighted_codec.transfer import run_transfer

        result = run_transfer(_configuration(arguments))
    elif arguments.command == "analyses":
        from clear_weighted_codec.analyses import run_reported_analyses

        result = run_reported_analyses(_configuration(arguments))
    else:
        from clear_weighted_codec.system import measure_system

        result = measure_system(_configuration(arguments))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
