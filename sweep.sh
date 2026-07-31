#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${PYTHON_BIN:-$root/../.clear-weighted-codec-venv/bin/python}"
seeds="${SEEDS:-42 43 44 45}"
full_rates="${FULL_RATES:-100 300 550 1000 3000}"
external_rates="${EXTERNAL_RATES:-75 150 300 600 1200}"

for seed in $seeds; do
  detector="$root/runs/bootstrap/rd300/seed${seed}/mask_best.pt"
  "$python_bin" -m clear_weighted_codec.cli train \
    --config "$root/configs/bootstrap_detector.yaml" \
    --set "runtime.seed=$seed"
  for rate in $full_rates; do
    "$python_bin" -m clear_weighted_codec.cli train \
      --config "$root/configs/train_control.yaml" \
      --set "runtime.seed=$seed" \
      --set "loss.rate_weight=$rate"
    "$python_bin" -m clear_weighted_codec.cli train \
      --config "$root/configs/train_full.yaml" \
      --set "runtime.seed=$seed" \
      --set "loss.rate_weight=$rate" \
      --set "method.detector.checkpoint=$detector"
  done
  for family in elic minnen; do
    for rate in $external_rates; do
      "$python_bin" -m clear_weighted_codec.cli train \
        --config "$root/configs/train_${family}.yaml" \
        --set "runtime.seed=$seed" \
        --set "loss.rate_weight=$rate"
    done
  done
done
