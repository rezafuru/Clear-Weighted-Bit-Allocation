# Reproduction contract

## Canonical Sequence

1. Run `./setup.sh`.
2. Run `./run.sh prepare-data`.
3. Run `./sweep.sh`.
4. Run `./run.sh evaluate-sweep` and `./run.sh aggregate-rd`.
5. Run the frozen transfer and spatial analyses with `./run.sh transfer` and `./run.sh analyses`.
6. Train the selected clear-weighted rate-weight-10000 and cloud-agnostic rate-weight-4567 checkpoints for seeds 42 through 45.
7. Train one native readout per selected codec seed.
8. Emit progressive validation and test traces from each selected checkpoint.
9. Register the progressive traces and common-detector trace in `configs/network.yaml`, then run `./run.sh network-capacity`, `./run.sh network-heldout`, and `./run.sh network-references`.
10. Run the primary onboard measurement on the named Orin Nano cell.
11. Run `./run.sh figures`, `./run.sh verify`, and `./run.sh report`.

## Data

The deterministic AllClear subset contains 280 train, 24 validation, and 48 test ROIs. The final scan must return the following counts.

| Split | S2 files | Readable labeled pairs |
|---|---:|---:|
| train | 25,407 | 25,382 |
| val | 2,041 | 2,039 |
| test | 4,057 | 4,052 |

The fixed valprop population contains 501 validation frames selected by the registered cloud-bin procedure and returned in source-path order. Its ordered relative-path SHA-256 is pinned in `manifests/data.yaml`.

The codec input is B4, B3, B2. The training detector input is B8, B4, B3, B2. Cloud labels equal one and clear labels equal zero.

## Codec Training

- Codec and detector seeds are 42, 43, 44, and 45.
- Canonical training uses 120 epochs, batch size 16, learning rate `5e-5`, validation every two epochs, and AMP disabled.
- The joint RD300 bootstrap keeps the detector gradient attached to the clear-weighted distortion.
- Later codec runs freeze the seed-matched detector selected by validation RD loss.
- Clear-weighted and cloud-agnostic rate weights are 100, 300, 550, 1000, and 3000 for the compression curves.
- The network-selected rate weights are 10000 for clear-weighted and 4567 for cloud-agnostic.
- Real-byte evaluation counts hyperlatent, anchor, and non-anchor output bytes.
- Cross-objective comparisons use matched clear-region quality.

## Frozen Transfer

The AllClear-trained codecs and detector run on the 975-frame CloudSEN12+ test split without retraining or recalibration. BD-rate uses rate weights 100, 300, and 1000 over four codec seeds. Thick and thin cloud labels define the CloudSEN12+ deletion complement.

## Progressive Coding

The base layer contains hyperlatent and checkerboard anchor streams. Base reconstruction fills missing non-anchor positions with conditional means. The refinement layer contains the non-anchor stream and recovers the unchanged full reconstruction. Each layer includes a 16-byte header.

The semantic readout is trained for 40 epochs on a deterministic 2,000-frame training subset and selected on the fixed 501-frame valprop population. Reported accuracy uses all 4,052 held-out test tiles per codec seed. It uses batch size 16, learning rate `1e-3`, and seed `10000 + codec_seed`. Its layers are 1 by 1 convolution from 384 to 128 channels, 3 by 3 convolution from 128 to 64 channels, and 1 by 1 convolution from 64 channels to one logit. ReLU follows the first two convolutions. Targets are 16 by 16 average-pooled cloud masks.

The readout consumes detached side parameters captured during `codec.compress`. The emitted bytes must be identical with and without the readout hook.

## Network Protocol

- The source pool contains 4,052 region-disjoint test frames.
- Exponential tilting targets 90% mean non-clear fraction computed from reference-clear pixels.
- Each contact receives 300 arrivals.
- Base and full deadlines are one and three contacts after arrival.
- Storage equals three cloud-agnostic validation capture volumes.
- Transmission resumes at byte offsets.
- The physical contact shape contains 15 measured weights and repeats once for heldout evaluation.
- Capacity response uses fractions 0.20, 0.30, 0.40, 0.50, 0.75, 1.00, and 1.25 with backlog seeds 0 through 4.
- Heldout evaluation uses codec seeds 42 through 45, backlog seeds 400 through 404, capacity fractions 0.25 and 0.35, three registered interruptions, two profiles, and three schedulers.
- The heldout Cartesian product contains 720 rows.

DPMW freezes pressure after arrivals and storage eviction at each contact. Eviction discards refinements in increasing native-value density, then bases in the same order. Base eviction also discards its refinement. Positive-weight service uses the paper tie order. A base completed within a contact immediately exposes its refinement under the frozen pressure. Expired work runs only after positive-weight work.

The post-hoc reference replay changes only the positive-service scalar index. The offline bound knows future arrivals and capacities, omits unscored traffic, and relaxes the base deadline. HiGHS uses relative gap `1e-6`. The crossed bootstrap resamples codec seeds and backlog orders with replacement while retaining event and capacity cells as fixed strata.

The fixed two-stage comparator solves the current-contact due-base objective exactly, retains at least 99% of its optimum, then maximizes due refinements. Deadline interleave serves due bases, due refinements, future bases, and future refinements in that order. Both comparators resume partial layers.

## Retained Results

`results/network` contains the values reported in the networking figures, tables, and prose. `manifests/results.yaml` binds every retained file by SHA-256. The complete reference and oracle trial grids are generated under `runs/network` and are not retained.

The 264 MB scheduler audit stream and trained weights are external. The release includes the controller, grid runners, registered protocol, compact plotted values, and source identities. It contains no workstation paths.

The heldout grid can run without the scheduler audit bundle. Fresh `paper_eligibility` requires the selection, trial, contact-timing, and compressed scheduler-audit paths under `network_grid.heldout_audits`. Without that bundle, the summary reports `paper_eligibility` as false and preserves the source-bound `reported_paper_eligibility` separately.

## Onboard Measurement

The primary system cell uses the trained seed-45 RD300 full encoder and the first registered valprop frame. It uses FP16, batch size one, Orin Nano 15 W mode, maximum clocks, no TensorRT, 30 warm-up calls, and 100 measured calls. The timed span includes tile conversion, host-to-device transfer, neural symbol generation, device-to-host transfer, and entropy coding.

The measurement command checks the checkpoint and input hashes, hardware identity and clocks, exact equality between live and retained entropy tables, RANSKit and CompressAI stream parity, decoding, repeated graph replay, and paired rail-window hashes before writing the result.

## Figures

`./run.sh figures` emits the nine PDFs referenced by the active evaluation. The network plots read only `results/network`. The compression, deletion, codelength, per-image, survivor, and energy plots read their corresponding compact result or asset files.

## External Inputs

- AllClear imagery and masks
- trained codec, detector, and readout checkpoints
- target-device rail-sensor capture files
- progressive codec traces, common-detector scores, and scheduler-audit exports
