# Project specification

## User problem

Teams often choose a CNN or ViT from headline accuracy, then discover that the comparison used different data augmentation, parameter counts, compute, seeds, or test preprocessing. The resulting model choice is hard to defend and may not survive deployment constraints.

Vision Model Selector makes the comparison explicit and reproducible. The package validates experiment metadata, enforces deterministic evaluation, checks budget comparability, and converts measured results into an auditable decision report.

## Research question

Under matched parameter, optimization, data, and hardware budgets, when does a compact vision transformer outperform a convolutional model on quality, robustness, calibration, and operational efficiency?

The tool must not encode “CNN wins on small data” or “ViT wins at scale” as a fixed answer. Those are hypotheses to test. Measurements dominate the recommendation; task-level priors are exposed and small.

## Milestone 1: decision and evaluation scaffold

Included:

1. Typed experiment configuration loaded from TOML.
2. Validation of metric ranges, seeds, unique candidate names, and decision weights.
3. A guard that rejects known stochastic evaluation transforms.
4. Stable evaluation fingerprints for result traceability.
5. Parameter and training-FLOP budget comparison.
6. Hard filtering for parameter and latency limits.
7. Transparent multi-objective scoring and Markdown/JSON reports.
8. ReLU variance-propagation helpers that expose why He initialization uses variance `2 / fan_in`.
9. CLI, tests, examples, and CI.

Not included yet:

- dataset downloads;
- training loops or distributed execution;
- a learned meta-model for architecture selection;
- benchmark claims based only on the example numbers;
- automatic deployment.

## Matched-budget experiment design

### Data controls

- Use one versioned dataset snapshot and checksum manifest.
- Create train, validation, and test splits once; persist only identifiers or indices permitted by the dataset license.
- Apply stochastic augmentation only to training.
- Use a deterministic evaluation transform for validation and test.
- Never tune on the test set.
- Run data-scale studies at fixed fractions such as 1%, 10%, 25%, 50%, and 100%.

### Model controls

Compare at least:

- a compact CNN;
- a residual CNN, if compute permits; and
- a compact ViT using patch embeddings and pre-normalized transformer blocks.

Match parameter count within a declared tolerance, defaulting to 5%. Also report inference FLOPs and activation memory; equal parameters alone do not imply equal runtime.

### Optimization controls

- Give each architecture the same number of training examples and optimizer-search trials.
- Report both fixed-step and fixed-wall-clock results.
- Declare optimizer, learning-rate schedule, warmup, weight decay, label smoothing, augmentation, and precision.
- Use at least three predeclared seeds.
- Select checkpoints using validation data only.

Architecture-specific recipes may be necessary. When recipes differ, distinguish a “same recipe” diagnostic from a “best fair recipe under equal search budget” comparison.

### Initialization study

For a ReLU stack, the approximate per-layer variance multiplier is:

`fan_in * weight_variance / 2`

The expected regimes are:

- `1 / fan_in`: shrinking activations and gradients;
- `2 / fan_in`: approximately stable propagation (He initialization);
- `4 / fan_in`: growing activations and gradients.

The package calculates this idealized trace. A later training integration should log empirical activation and gradient distributions rather than treating the approximation as proof.

### Evaluation protocol

Primary metrics:

- held-out accuracy;
- negative log likelihood;
- expected calibration error;
- corruption accuracy or mean corruption error;
- p50 and p95 batch-one latency;
- parameter count, peak memory, and measured throughput.

Required reporting:

- mean, standard deviation, and per-seed values;
- hardware and software versions;
- transform and split fingerprints;
- parameter and compute gaps;
- confidence intervals where possible;
- failed runs and negative findings.

### Robustness suite

Use license-compatible corruption datasets or transformations covering noise, blur, brightness, contrast, occlusion, and compression. The unmodified test distribution and every corruption family must remain distinct in reporting.

### Statistical interpretation

Treat differences smaller than run-to-run variation as inconclusive. The baseline selector exposes an uncertainty warning when accuracy intervals overlap; a future milestone should add paired bootstrap intervals and equivalence testing.

## Baseline decision model

Eligible candidates receive a weighted score over:

- accuracy;
- corruption accuracy;
- calibration quality (`1 - ECE`);
- latency efficiency relative to the declared limit; and
- parameter efficiency relative to the declared limit.

Metrics are bounded to `[0, 1]`. Weights must sum to one. A small, explicit architecture prior can represent the data regime when evidence is sparse, but it is capped and listed in the report.

The report includes component scores so a reviewer can reproduce the decision by hand. It is not a statistically learned selector.

## Milestone 2 candidates

- PyTorch CNN and ViT reference implementations behind an optional dependency.
- Training and profiling adapters.
- CIFAR-10/100 and domain-dataset manifests without redistributing data.
- Repeated-seed orchestration and confidence intervals.
- Calibration and corruption evaluators.
- MLflow or Weights & Biases export adapters.

## Milestone 3 candidates

- Multi-GPU execution and utilization measurements.
- Pareto-front selection instead of a single weighted score.
- Learned performance predictors trained only on properly licensed benchmark metadata.
- Deployment profilers for CPU, CUDA, and edge runtimes.

## Acceptance criteria for milestone 1

- `python -m unittest discover -s tests -v` passes on Python 3.11 and 3.12.
- A stochastic evaluation transform causes validation to fail.
- The checked-in example validates and produces Markdown and JSON reports.
- Changing task weights can change the winning candidate.
- Budget violations are clearly reported.
- No dataset, course solution, or trained checkpoint is included.
