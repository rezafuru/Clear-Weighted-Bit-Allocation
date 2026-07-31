# Paper-to-code map

| Paper section | Implementation | Configuration or evidence | Command |
|---|---|---|---|
| Clear-Weighted Training Objective | `losses.py`, `detector.py`, `training.py` | `configs/bootstrap_detector.yaml`, `configs/train_full.yaml` | `./run.sh bootstrap-detector`, `./run.sh train-full` |
| Rate-Allocation Interpretation | `losses.py`, `training.py` | `configs/base.yaml`, `sweep.sh` | `./sweep.sh` |
| Progressive Codec Interface | `codec.py`, `progressive.py`, `progressive_evaluation.py` | `configs/eval_progressive.yaml`, `results/network/progressive_quality.csv` | `./run.sh evaluate-progressive`, `./run.sh network-references` |
| Codec-Native Semantic Value | `progressive.py`, `readout.py` | `configs/readout.yaml`, `results/network/readout_accuracy.csv` | `./run.sh train-readout`, `./run.sh network-references` |
| Contact and Queue Model | `scheduling.py`, `network_evaluation.py` | `configs/network.yaml` | `./run.sh network-trace` |
| Deadline Pressure | `deadline_pressures` in `scheduling.py` | `configs/network.yaml` | `./run.sh network-trace` |
| Base and Refinement Weights | `deadline_weight` in `scheduling.py` | `configs/network.yaml` | `./run.sh network-trace` |
| Causal Service Rule | `schedule_dpmw` in `scheduling.py` | `configs/network.yaml` | `./run.sh network-trace` |
| Progressive Capacity Response | `network_inputs.py`, `network_capacity.py`, `scheduling.py` | `configs/network.yaml`, `results/network/progressive_capacity.csv`, `results/network/capacity_inference.csv` | `./run.sh network-capacity` |
| Deadline-Pressure Scheduling | `network_heldout.py`, `network_references.py`, `scheduling.py` | `results/network/dpmw_capacity.csv`, `results/network/dpmw_contrasts.csv`, `results/network/dpmw_mechanism.csv`, `results/network/dpmw_utilization.csv`, `results/network/dpmw_references.csv`, `results/network/dpmw_oracle.csv`, `results/network/dpmw_bootstrap.csv`, `results/network/dpmw_ablation.csv` | `./run.sh network-heldout`, `./run.sh network-references` |
| Matched Clear-Region Quality | `evaluation.py`, `network_inputs.py`, `results.py` | `configs/eval_sweep.yaml`, `configs/network.yaml`, `results/bdrate.csv`, `results/network/network_quality.csv` | `./run.sh aggregate-rd`, `./run.sh network-capacity` |
| Conditional Codelength | `analyses.py` | `assets/figures/codelength_maps.npz`, `results/codelength_ratio.csv` | `./run.sh analyses`, `./run.sh figures --figure maps` |
| Per-Image Effects | `evaluation.py`, `clear_weighted_visualization/per_image.py` | `results/figures/per_image_contours.csv`, `results/figures/per_image_bytes.csv` | `./run.sh figures --figure per-image` |
| Capture-Time Deletion | `transfer.py`, `clear_weighted_visualization/deletion.py` | `results/capture_deletion.csv`, `results/figures/deletion_ceiling.csv` | `./run.sh transfer`, `./run.sh figures --figure deletion` |
| Frozen Cross-Dataset Transfer | `transfer.py` | `configs/transfer.yaml`, `results/transfer.csv` | `./run.sh transfer` |
| Scoring Sensitivity | `analyses.py` | `results/region_sensitivity.csv` | `./run.sh analyses` |
| Onboard Realization and Onboard Cost | `system.py`, `entropy.py` | `results/system_measurements.csv`, `results/system_fused_p99.csv`, `results/system_stage_trace.csv`, `results/system_energy_trace.csv`, `results/figures/survivor.csv` | `./run.sh measure-system`, `./run.sh figures --figure energy` |

The codec stream order is anchor, non-anchor, hyperlatent. Network base bytes combine hyperlatent and anchor bytes with one layer header. Refinement bytes combine non-anchor bytes with the second header.

The semantic readout observes detached hyper-synthesis side parameters during the same `compress` call that emits the bitstream. It does not run the training detector.

The scheduler state contains item identity, arrival, layer residuals, native value, and feasibility. Reference clear pixels and reconstruction quality remain evaluator inputs and cannot affect service.
