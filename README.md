# Vision Model Selector

Choose between a convolutional network and a vision transformer using measured evidence, explicit constraints, and reproducible evaluation—not architecture fashion.

Vision Model Selector turns a small experiment manifest into a decision report that:

- rejects stochastic test pipelines before they can contaminate results;
- checks whether candidates actually satisfy the same parameter and training-compute budget;
- scores quality, robustness, calibration, latency, and model size using priorities you control;
- records uncertainty, budget gaps, evaluation fingerprints, and trade-offs; and
- keeps the decision auditable as new experiment results arrive.

The first milestone is intentionally lightweight. It does not download data or train a hidden model. It supplies the trustworthy decision and reporting layer around CNN-versus-ViT experiments.

## Quick start

Python 3.11 or newer is required.

```bash
python -m pip install -e .
vision-model-selector validate --config configs/cifar10_matched.toml
vision-model-selector recommend --config configs/cifar10_matched.toml
vision-model-selector init-trace --fan-in 256 --depth 10 --preset he
python -m unittest discover -s tests -v
```

To save a report:

```bash
vision-model-selector recommend \
  --config configs/cifar10_matched.toml \
  --output reports/cifar10_baseline.md
```

No dataset is bundled or downloaded by these commands.

## What the example demonstrates

The example manifest describes two candidates evaluated on the same deterministic split and preprocessing pipeline. Candidate metrics are measurements supplied by the researcher. The selector filters candidates that violate hard deployment constraints, applies the declared decision weights, and produces both a recommendation and a list of caveats.

The recommendation is evidence-dependent. Change the robustness, calibration, latency, or size measurements—or change the task priorities—and the decision may change.

## Configuration shape

```toml
[project]
name = "cifar10-matched-budget"

[task]
training_examples = 45000
classes = 10
image_height = 32
image_width = 32
channels = 3
max_parameters = 5200000
max_latency_ms = 8.0

[priorities]
quality = 0.45
robustness = 0.20
calibration = 0.15
latency = 0.10
model_size = 0.10

[evaluation]
seed = 4771
split_id = "cifar10:v1:train45k-val5k-test10k"
deterministic = true
train_transforms = ["random_crop", "random_horizontal_flip", "normalize"]
eval_transforms = ["normalize"]

[[candidates]]
name = "small-cnn"
architecture = "cnn"
parameters = 4980000
training_flops = 1.18e15
latency_ms = 2.9
accuracy = 0.842
accuracy_std = 0.003
corruption_accuracy = 0.704
ece = 0.041
seeds = [11, 29, 47]
```

See [PROJECT_SPEC.md](PROJECT_SPEC.md) for the matched-budget research protocol and [MODEL_CARD.md](MODEL_CARD.md) for limitations.

## Repository map

```text
src/vision_model_selector/  reusable schemas, validation, scoring, and reporting
configs/                    versioned experiment manifests
examples/                   usage examples
tests/                      regression and safety tests
reports/                    generated-report destination (no claims yet)
.github/workflows/          continuous integration
```

## Scope and claims

This package is an experiment-decision tool, not an automatic architecture oracle. Its baseline score is transparent and deliberately simple. A credible portfolio result should pair it with repeated training runs, confidence intervals, matched compute, robustness evaluation, and a written account of negative results.

## Data, provenance, and licensing

- [DATA_USAGE.md](DATA_USAGE.md) explains the no-bundled-data policy.
- [PROVENANCE.md](PROVENANCE.md) documents the clean reimplementation boundary.
- [LICENSE](LICENSE) makes the independently written code reusable under the MIT License.
