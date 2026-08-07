# Reports

This directory contains the reviewed, Git-safe outputs from the completed CIFAR-100 random-initialization study. The evidence covers two custom architectures, three seeds, 100 epochs per run, and training commit `85c672915ba495340a4df0713c55fdd7647001c3`.

The repository stores measurements and reports, not the large training checkpoints. Checkpoints remain in the checksum-verified Google Drive artifact namespace.

## Included evidence

| File | Purpose |
| --- | --- |
| [cifar100-random-init-measured.toml](cifar100-random-init-measured.toml) | Supplies the aggregated candidate measurements to the decision layer. |
| [cifar100-random-init-measured.summary.json](cifar100-random-init-measured.summary.json) | Preserves per-seed metrics, data and evaluation contracts, software and hardware profiles, and training provenance. |
| [cifar100-random-init-report.md](cifar100-random-init-report.md) | Presents the human-readable weighted recommendation. |
| [cifar100-random-init-report.json](cifar100-random-init-report.json) | Presents the same recommendation and score components for programmatic use. |
| [scratch-study-outcomes.svg](figures/scratch-study-outcomes.svg) | Shows the paired three-seed quality, noise, ECE, and T4 latency tradeoffs. |
| [selector-margin-decomposition.svg](figures/selector-margin-decomposition.svg) | Shows how each declared priority contributes to the final score margin. |

The measured configuration uses a reader-facing project name. The summary retains the immutable source experiment identifier, configuration fingerprint, and Git commit.

## Interpretation boundaries

- The reported variation is sample standard deviation across seeds `11`, `29`, and `47`, not an inferential confidence interval.
- The corruption result covers deterministic Gaussian noise with pixel standard deviation `0.15`; it does not represent CIFAR-100-C or general robustness.
- The latency result covers batch-one tensor transfer, input adaptation, and model forward execution on a Tesla T4. It excludes image decoding and CPU transforms.
- The training-FLOP values are estimates based on forward MACs and examples seen.
- The full ImageNet-transfer study remains pending and has no result in this directory.

## How to regenerate the reports and figures

From the repository root, run:

```console
$ vision-model-selector validate \
    --config reports/cifar100-random-init-measured.toml

$ vision-model-selector recommend \
    --config reports/cifar100-random-init-measured.toml \
    --format markdown \
    --output reports/cifar100-random-init-report.md

$ vision-model-selector recommend \
    --config reports/cifar100-random-init-measured.toml \
    --format json \
    --output reports/cifar100-random-init-report.json

$ python scripts/generate_result_figures.py

$ python scripts/generate_result_figures.py --check
```
