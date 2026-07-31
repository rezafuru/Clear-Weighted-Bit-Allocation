#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${PYTHON_BIN:-$root/../.clear-weighted-codec-venv/bin/python}"
command_name="${1:-verify}"
shift || true

case "$command_name" in
  verify)
    "$python_bin" -m clear_weighted_codec.cli verify --root "$root" "$@"
    ;;
  prepare-data)
    "$python_bin" -m clear_weighted_codec.cli prepare-data --config "$root/configs/data.yaml" "$@"
    ;;
  bootstrap-detector)
    "$python_bin" -m clear_weighted_codec.cli train --config "$root/configs/bootstrap_detector.yaml" "$@"
    ;;
  train-full)
    "$python_bin" -m clear_weighted_codec.cli train --config "$root/configs/train_full.yaml" "$@"
    ;;
  train-control)
    "$python_bin" -m clear_weighted_codec.cli train --config "$root/configs/train_control.yaml" "$@"
    ;;
  train-elic)
    "$python_bin" -m clear_weighted_codec.cli train --config "$root/configs/train_elic.yaml" "$@"
    ;;
  train-minnen)
    "$python_bin" -m clear_weighted_codec.cli train --config "$root/configs/train_minnen.yaml" "$@"
    ;;
  train-network-cw)
    "$python_bin" -m clear_weighted_codec.cli train --config "$root/configs/train_network_cw.yaml" "$@"
    ;;
  train-network-ca)
    "$python_bin" -m clear_weighted_codec.cli train --config "$root/configs/train_network_ca.yaml" "$@"
    ;;
  train-readout)
    "$python_bin" -m clear_weighted_codec.cli train-readout --config "$root/configs/readout.yaml" "$@"
    ;;
  evaluate-progressive)
    "$python_bin" -m clear_weighted_codec.cli evaluate-progressive --config "$root/configs/eval_progressive.yaml" "$@"
    ;;
  network-trace)
    "$python_bin" -m clear_weighted_codec.cli network-trace --config "$root/configs/network.yaml" "$@"
    ;;
  network-capacity)
    "$python_bin" -m clear_weighted_codec.cli network-capacity --config "$root/configs/network.yaml" "$@"
    ;;
  network-heldout)
    "$python_bin" -m clear_weighted_codec.cli network-heldout --config "$root/configs/network.yaml" "$@"
    ;;
  network-references)
    "$python_bin" -m clear_weighted_codec.cli network-references --config "$root/configs/network.yaml" "$@"
    ;;
  transfer)
    "$python_bin" -m clear_weighted_codec.cli transfer --config "$root/configs/transfer.yaml" "$@"
    ;;
  analyses)
    "$python_bin" -m clear_weighted_codec.cli analyses --config "$root/configs/analyses.yaml" "$@"
    ;;
  evaluate)
    "$python_bin" -m clear_weighted_codec.cli evaluate --config "$root/configs/eval_real_bytes.yaml" "$@"
    ;;
  evaluate-sweep)
    "$python_bin" -m clear_weighted_codec.cli evaluate-sweep --config "$root/configs/eval_sweep.yaml" "$@"
    ;;
  aggregate-rd)
    "$python_bin" -m clear_weighted_codec.cli aggregate-rd --config "$root/configs/eval_sweep.yaml" "$@"
    ;;
  measure-system)
    "$python_bin" -m clear_weighted_codec.cli measure-system --config "$root/configs/system.yaml" "$@"
    ;;
  compare-entropy)
    "$python_bin" -m clear_weighted_codec.cli compare-entropy --config "$root/configs/compare_entropy.yaml" "$@"
    ;;
  figures)
    "$python_bin" -m clear_weighted_visualization.cli --root "$root" --output "$root/runs/figures" "$@"
    ;;
  report)
    "$python_bin" -m clear_weighted_codec.cli report --root "$root" "$@"
    ;;
  *)
    printf 'unknown command: %s\n' "$command_name" >&2
    exit 2
    ;;
esac
