# Colab training runner

`colab_runner.ipynb` is a thin launcher for the repository's tested command-line training code. It contains no model or training implementation and does not push to GitHub.

Open it in Colab:

<https://colab.research.google.com/github/ayo-aa/cnn-vs-vit-model-selector/blob/main/notebooks/colab_runner.ipynb>

## Before a run

1. Commit and push the code you want to train from VS Code.
2. In the notebook's first code cell, select a Git branch, tag, or commit SHA and a checked-in training configuration. The launcher resolves that reference to one exact commit and records the SHA. For a run that may span multiple Colab sessions, replace `main` with that printed SHA before continuing.
3. Select a GPU runtime in Colab.
4. Mount only the Google Drive account where you want training artifacts stored.
5. Start with `configs/training/cifar100_smoke.toml`, then run
   `configs/training/cifar100_pretrained_smoke.toml` to verify the transfer path.
   Move to a full configuration only after both short tests complete.

The full scratch study is in `cifar100_random_init.toml`. The separate ImageNet-transfer study is in `cifar100_pretrained.toml`; it asks a different research question and should not be mixed into the random-initialization comparison.

## Where files belong

| Location | Contents |
| --- | --- |
| GitHub repository | Source, tests, configurations, the output-free launcher, small JSON/CSV summaries, report prose, and small figures |
| Google Drive | Resume checkpoints, optimizer/scheduler state, raw metrics, logs, profiler traces, environment details, and result bundles |
| GitHub Release | A verified final inference checkpoint, exact configuration, preprocessing contract, model card, evaluation summary, and SHA-256 checksum |

Raw datasets, per-epoch checkpoints, credentials, and large logs do not belong in Git. The repository's `.gitignore` blocks common generated artifacts.

## Restart behavior

Colab runtimes are temporary. The runner passes `--resume auto`, so each candidate/seed run can continue from its newest compatible checkpoint in Drive. A checkpoint should only be reused when its configuration, model, split fingerprint, and Git commit match the requested run. Full `.pt` resume checkpoints include pickle-bearing optimizer and RNG state; never pass an untrusted downloaded file to `--resume`.

Training uses Colab's local disk for dataset and compute-heavy I/O. Drive is the persistence layer, not the live training filesystem. If a runtime disappears, reopen the notebook with the same Git reference, configuration, candidates, seeds, and Drive subdirectory. Do not change the Git reference halfway through a resumed experiment.

Each successful checkpoint copy is checksum-verified before it becomes eligible for
auto-resume, and only the two newest verified checkpoints are retained per
candidate/seed. A changed Colab GPU does not invalidate accuracy or calibration
evidence. It does make latency incomparable, so aggregation automatically gives
latency zero ranking weight and re-normalizes the remaining declared priorities.
Aggregation still requires one Python/PyTorch/torchvision software profile across
the study; environment changes are recorded rather than silently blended.

Use `--resume none` only when intentionally starting a new run lineage. It removes
older verified resume checkpoints from that candidate/seed Drive namespace so a
later `--resume auto` cannot revive an epoch from the abandoned run.

## Progress and interruption behavior

Cell 4 streams the training command's output into Colab. The output identifies each candidate and seed, reports epoch boundaries, and marks clean evaluation, corrupted-image evaluation, latency measurement, and export. The runner does not print per-batch updates, so a full epoch can remain quiet while the GPU processes it.

When you stop Cell 4, the notebook stops the training process and its data-loader workers together. The newest completed, checksum-verified Drive checkpoint remains available. Rerun Cell 4 with the same immutable inputs and `RESUME = "auto"` to continue; the runner repeats only an epoch that was incomplete when the process stopped.

## After training

The notebook aggregates only a complete, non-truncated study, invokes the selector,
and writes checksum-verified Markdown/JSON reports to Drive. Review those small
artifacts locally before committing summaries or figures. Publish a final model
weight only after verifying its metrics and license; use a GitHub Release rather
than committing it to repository history.

The notebook installs `.[train]`, which includes the full experiment runner and transfer-learning dependencies. For local work that only needs the PyTorch model and data layer, install `.[ml]`.
