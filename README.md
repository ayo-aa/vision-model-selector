# CNN vs. ViT: Vision Model Selector

A reproducible system for choosing between vision architectures based on accuracy, reliability, and inference speed.

## TL;DR

CNN vs. ViT: Vision Model Selector compares a residual convolutional neural network (CNN) with a Vision Transformer (ViT) under controlled parameter counts, compute, data, training, and evaluation conditions.

- Implements the residual CNN, multi-head self-attention, and transformer blocks directly with PyTorch primitives.
- Trains both architectures from random initialization on CIFAR-100.
- Defines a separate ImageNet-transfer study with reviewed ResNet10t and DeiT-Tiny checkpoints.
- Measures accuracy, calibration, Gaussian-noise response, latency, throughput, memory, and compute.

**Current empirical status:** The scratch study is complete: six checksum-verified 100-epoch runs. Across seeds `11`, `29`, and `47`, the residual CNN reaches 60.96% ± 0.18 percentage points clean top-1 accuracy, while the compact ViT reaches 55.62% ± 0.37. The ViT performs better under the one deterministic Gaussian-noise condition and has lower expected calibration error (ECE). Values are mean ± sample standard deviation; the transfer study remains pending.

## Abstract

This project investigates when a compact Vision Transformer outperforms a residual CNN when model size, estimated compute, data, training, and evaluation conditions are controlled. The primary experiment trains custom implementations of both architectures from random initialization on CIFAR-100. It uses a deterministic, class-stratified 45,000/5,000 training and validation split, the official 10,000-image test set, and three experimental seeds. A separate study evaluates ImageNet-pretrained ResNet10t and DeiT-Tiny models under a shared transfer-learning protocol.

The evaluation covers predictive quality, calibration, noise response, latency, throughput, peak accelerator memory, and estimated compute. Per-seed measurements retain model, data, code, checkpoint, preprocessing, and hardware provenance. The completed scratch study finds a tradeoff rather than a universal winner: the CNN leads clean accuracy and Tesla T4 runtime, while the ViT leads the tested noise condition and ECE. Under the declared priorities, the selector recommends the CNN, but the recommendation depends strongly on the T4 latency measurement. The full transfer study remains pending.

## Motivation and contributions

Model comparisons can produce misleading conclusions when they use different parameter counts, training compute, data augmentation, validation rules, seeds, or test preprocessing. The project makes those choices explicit and checks them before it produces a recommendation.

The project combines four technical contributions:

1. **Model implementation:** Custom convolutional and attention-based architectures built from low-level PyTorch components.
2. **Training system:** Cross-environment training, evaluation, checkpointing, resumption, and profiling for local and Colab execution.
3. **Research design:** Controlled architecture comparisons with separate scratch and transfer-learning questions.
4. **Decision analysis:** Reproducible recommendations derived from raw experimental measurements and explicit trade-offs.

## Research design

### Study A: Learn from scratch

The primary study asks how convolutional and attention-based inductive biases behave when both candidates:

- start from random weights;
- use the same CIFAR-100 examples and fixed split;
- use the same optimizer family, schedule, evaluation policy, and seeds;
- remain within a 5% parameter tolerance and a 10% forward-MAC tolerance; and
- select their best checkpoint from validation accuracy, not test accuracy.

The study compares the following candidates:

| Candidate | Parameters | Forward MACs | Main structure |
| --- | ---: | ---: | --- |
| Scratch residual CNN | 959,452 | 67,922,688 | Four residual stages with local 3×3 convolutions. |
| Scratch compact ViT | 955,236 | 67,614,976 | 4×4 patches, seven transformer blocks, four attention heads. |

The pair differs by approximately 0.44% in parameters and 0.45% in estimated forward MACs.

### Study B: Transfer public representations

The transfer study asks how public ImageNet representations adapt to CIFAR-100 under one fine-tuning protocol. The study does not answer the from-scratch research question, so the reporting pipeline keeps its results separate.

| Candidate | Parameters | Forward MACs | Starting point |
| --- | ---: | ---: | --- |
| Pretrained ResNet10t | 4,973,788 | 1,096,798,208 | `resnet10t.c3_in1k` |
| Pretrained DeiT-Tiny | 5,543,716 | 1,253,510,400 | `deit_tiny_patch16_224.fb_in1k` |

The project pins `timm==1.0.28`, checks the downloaded state against a reviewed SHA-256 digest, maps the DeiT weights into the custom transformer implementation, and verifies feature parity before fine-tuning.

## System design

```mermaid
flowchart LR
    A["CIFAR-100"] --> B["Fixed stratified split"]
    B --> C["Scratch residual CNN"]
    B --> D["Custom Vision Transformer"]
    B --> E["Separate pretrained transfer arm"]
    C --> F["Shared evaluation protocol"]
    D --> F
    E --> F
    F --> G["Per-seed metrics and provenance"]
    G --> H["Validated aggregation"]
    H --> I["Model-selection report"]
    C -. "full training state" .-> J["Google Drive checkpoints"]
    D -. "full training state" .-> J
    E -. "full training state" .-> J
    J -. "resume" .-> C
    J -. "resume" .-> D
    J -. "resume" .-> E
```

The Colab notebook contains orchestration code only. The reusable implementation remains in **src/vision_model_selector/** so local runs, tests, and Colab runs execute the same code.

## Model implementation

### Residual CNN

The custom CNN contains:

- a 3×3 convolutional stem;
- four residual stages with explicit projection shortcuts;
- batch normalization and ReLU activations;
- deterministic spatial mean pooling;
- optional dropout; and
- a linear CIFAR-100 classifier.

The implementation uses He initialization for convolutional weights and exposes the stage widths and block counts through the experiment configuration.

### Vision Transformer

The custom ViT contains:

- a convolutional patch embedding;
- a learned class token and learned positional embedding;
- explicit query, key, and value projections;
- scaled dot-product multi-head self-attention;
- pre-normalized residual attention and MLP blocks;
- GELU activations; and
- a class-token prediction head.

The attention path does not call `torch.nn.MultiheadAttention` or a packaged transformer encoder. The central operation follows this structure:

```python
query_key_value = self.qkv(inputs).reshape(
    batch_size,
    token_count,
    3,
    self.heads,
    self.head_dim,
)
query, key, value = query_key_value.permute(2, 0, 3, 1, 4).unbind(dim=0)

scores = torch.matmul(query, key.transpose(-2, -1)) * self.scale
probabilities = torch.softmax(scores, dim=-1)
attended = torch.matmul(self.attn_drop(probabilities), value)
```

The complete implementation is available in [torch_models.py](src/vision_model_selector/torch_models.py).

## Data and evaluation

### Data split

The CIFAR-100 adapter has five reproducibility controls:

1. Data download remains disabled unless the run configuration explicitly enables it.
2. One deterministic, class-stratified split defines the training and validation sets.
3. Data-fraction experiments remain nested, so a smaller fraction is a subset of a larger fraction.
4. The official test set is reserved for final evaluation.
5. Split fingerprints, class counts, label metadata, normalization values, and source checksums accompany each run.

### Training protocol

The full scratch configuration declares:

- 100 epochs;
- three seeds: `11`, `29`, and `47`;
- AdamW optimization;
- linear warmup followed by cosine decay;
- automatic mixed precision on CUDA;
- gradient clipping;
- `label_smoothing = 0.0`; and
- validation-selected best weights.

The full transfer configuration uses 30 epochs and freezes each backbone for the first three epochs before fine-tuning the complete model.

### Evaluation metrics

Each completed run records:

- top-1 and top-5 accuracy;
- negative log likelihood;
- expected calibration error;
- Brier score;
- worst-class, per-class, and coarse-class accuracy;
- deterministic Gaussian-noise accuracy;
- batch-one p50 and p95 latency;
- training examples per second;
- parameter count and estimated forward MACs;
- estimated training FLOPs;
- peak accelerator memory; and
- hardware, software, Git, data, preprocessing, and checkpoint provenance.

The latency measurement includes post-dataset tensor transfer, model input adaptation, and model forward execution. It excludes dataset decoding and CPU-side dataset transforms.

## Reproducibility and failure handling

The training runner saves enough state to continue an interrupted run:

- model weights;
- optimizer, scheduler, and gradient-scaler state;
- Python, NumPy, CPU, CUDA, and data-loader random-number states;
- training history and best validation weights;
- resolved configuration and split fingerprints; and
- Git commit and pretrained-weight identity.

The artifact pipeline copies files atomically, verifies checksums, retains the two newest resume checkpoints, and prevents stale files from a failed attempt from entering an aggregate. The aggregation command rejects truncated test runs, incomplete seed sets, incompatible preprocessing, dirty Git state, changed model provenance, and incomparable hard latency constraints. Together, the manifest, training history, final metrics, checkpoint identity, and aggregate summary allow an external reviewer to trace a reported conclusion back to its seeds, model, code commit, split, preprocessing, environment, and source weights.

## Results status

| Study | Status | Claim |
| --- | --- | --- |
| Synthetic pipeline test | Passed locally. | Execution check only. |
| Short CIFAR-100 scratch test | Passed in Colab. | End-to-end verification only. |
| Short CIFAR-100 transfer test | Passed in Colab. | End-to-end verification only. |
| Full scratch study | Complete. | Six full runs passed checksum and provenance validation. |
| Full transfer study | Pending three-seed GPU training. | No result claimed yet. |

The [aggregate evidence](reports/cifar100-random-init-measured.summary.json) preserves per-seed metrics and provenance. The [decision report](reports/cifar100-random-init-report.md) records the measured scores and recommendation. The scratch results share one clean Git commit, one software profile, and one accelerator profile. No transfer result or inferential confidence interval is claimed.

## Research conclusions

*Status: Study A is complete; Study B remains pending. Accuracy, noise, ECE, latency, and throughput values use mean ± sample standard deviation across seeds `11`, `29`, and `47`. The standard deviation describes these runs; it is not a confidence interval.*

### Answer to the primary research question

Under this CIFAR-100 scratch protocol, the declared priority weights, and the Tesla T4 measurement context, the selector recommends the residual CNN. The CNN wins clean top-1 accuracy in every seed and has substantially lower measured batch-one latency. The compact ViT remains the stronger choice when performance under this exact Gaussian-noise condition or lower ECE matters more. The experiment therefore supports a conditional engineering decision, not a universal ranking of CNNs and transformers.

### Results at a glance

The study compares four signals that matter for deploying an image classifier. **Clean top-1 accuracy** is the share of ordinary test images for which the model's first answer is correct. **Gaussian-noise top-1 accuracy** repeats that check after adding controlled digital grain, so it is a narrow stress test rather than a guarantee about every kind of poor-quality image. **Clean-test ECE** asks whether the model's confidence is believable: predictions made at about 80% confidence should be correct about 80% of the time; lower ECE is better. **Tesla T4 batch-one latency** measures how long that GPU takes to make one prediction at a time after the image has been prepared; lower latency is better, and the measurement does not include upload or image-processing time.

For example, an online marketplace could use an image classifier to categorize seller product photos. Clean accuracy estimates how often ordinary photos would enter the correct category, while the noise test flags sensitivity to one controlled form of image degradation. ECE helps the product team set confidence thresholds so uncertain cases can be routed to human review, and batch-one latency indicates whether individual predictions can feel responsive. In this study, the CNN better supports normal-image accuracy and fast single-image responses, while the ViT performs better on the specific noise test and aligns confidence with accuracy more closely. A production decision would still require marketplace photos, realistic failure conditions, and end-to-end serving measurements.

![Four panels compare clean accuracy, Gaussian-noise accuracy, expected calibration error, and Tesla T4 latency for the residual CNN and compact ViT across three seeds.](reports/figures/scratch-study-outcomes.svg)

*Figure 1. Three-seed outcome tradeoff for the scratch-trained models. Small marks show seeds `11`, `29`, and `47`; large marks and whiskers show mean ± sample standard deviation. The figure keeps the Gaussian-noise and T4-specific boundaries visible.*

| Measurement | Residual CNN | Compact ViT | Comparison |
| --- | ---: | ---: | --- |
| Clean top-1 accuracy | **60.96% ± 0.18 pp** | 55.62% ± 0.37 pp | CNN +5.34 pp. |
| Clean top-5 accuracy | **86.51% ± 0.16 pp** | 82.92% ± 0.27 pp | CNN +3.58 pp. |
| Gaussian-noise top-1 accuracy | 5.03% ± 0.58 pp | **12.90% ± 0.94 pp** | ViT +7.87 pp. |
| Clean-test ECE | 0.1354 ± 0.0045 | **0.1179 ± 0.0045** | ViT lower by 0.0175. |
| Batch-one p50 latency | **3.142 ± 0.123 ms** | 10.495 ± 0.189 ms | CNN latency is 3.34× lower. |
| Training throughput | **1,573 ± 89 examples/s** | 1,156 ± 51 examples/s | CNN throughput is 1.36× higher. |
| Parameters | 959,452 | **955,236** | 0.44% gap. |
| Estimated forward MACs | 67.923 million | **67.615 million** | 0.45% gap. |
| Declared-priority score | **0.6136** | 0.5383 | CNN +0.0753. |

The latency measurement covers post-dataset tensor transfer, model input adaptation, and model forward execution on a Tesla T4. The measurement excludes image decoding and CPU transforms. The training-FLOP values in the checked-in evidence are estimates, not measured accelerator operations. The transfer study remains separate because scratch and transfer measurements answer different questions.

### Finding 1: Predictive quality

- **Evidence:** The CNN records clean top-1 results of 60.76%, 61.00%, and 61.11%; the ViT records 55.62%, 55.25%, and 55.98%. The CNN also leads mean top-5 accuracy by 3.58 percentage points and has lower mean negative log likelihood (1.596 versus 1.780).
- **Interpretation:** The 5.34-point top-1 difference has the same direction in every paired seed and is much larger than the observed within-model standard deviations. Three seeds support a stable descriptive result, but they do not justify a formal significance claim.
- **Practical meaning:** For this dataset, model scale, and shared training recipe, the CNN provides the stronger clean-image classifier.

### Finding 2: Robustness and calibration

- **Evidence:** The ViT leads Gaussian-noise top-1 accuracy by 7.87 percentage points and has ECE lower by 0.0175. The CNN has the lower clean-test Brier score (0.5392 versus 0.5942) and higher mean worst-class accuracy (26.67% versus 22.67%).
- **Interpretation:** The ViT preserves more accuracy under the tested perturbation and aligns confidence with accuracy more closely under ECE. The CNN's Brier-score advantage shows that one calibration statistic does not establish uniformly better probability quality.
- **Boundary:** The corruption is deterministic Gaussian noise with pixel standard deviation `0.15` on the `[0, 1]` image scale. Both candidates perform poorly in absolute terms. The result does not establish broad robustness and does not represent CIFAR-100-C.

### Finding 3: Operational efficiency

- **Evidence:** The models differ by 0.44% in parameters and 0.45% in estimated forward MACs, but the CNN records 3.142 ms mean p50 latency versus 10.495 ms for the ViT. The CNN also processes 1,573 training examples per second versus 1,156 for the ViT.
- **Interpretation:** Similar parameter and operation counts do not imply similar runtime. Kernel structure, memory access, and implementation behavior produce a 3.34× latency difference on the measured T4 path.
- **Decision sensitivity:** The selector weights clean quality at 45%, the noise condition at 20%, ECE at 15%, latency at 10%, and model size at 10%. Latency contributes 0.0701 of the CNN's 0.0753 score margin, or approximately 93%. Without the latency contribution, the CNN leads by only 0.0052 before renormalizing the remaining weights. The overall recommendation can change on other hardware or under different priorities.
- **Hardware context:** All six runs use a Tesla T4, CUDA 12.8, Python 3.12.13, PyTorch 2.11.0+cu128, and torchvision 0.26.0+cu128. Peak accelerator memory is not reported as a full-training comparison because resumed final sessions reset that counter.

![A diverging contribution chart shows clean quality and Tesla T4 latency favoring the residual CNN, while Gaussian-noise accuracy, expected calibration error, and model size favor the compact ViT.](reports/figures/selector-margin-decomposition.svg)

*Figure 2. Contribution of each declared priority to the CNN–ViT score margin. Positive values favor the CNN; negative values favor the ViT. The T4 latency term supplies +0.0701 of the net +0.0753 margin. The contributions encode the declared priorities, not statistical uncertainty or universal architecture quality.*

### Finding 4: Effect of ImageNet transfer

- **Evidence:** The short transfer configuration verifies model loading, weight mapping, training, evaluation, and export. The full 30-epoch, three-seed transfer study has not run.
- **Interpretation:** The project makes no claim about whether ImageNet transfer changes the architecture ranking.

### Practical recommendation

| Operating condition | Recommended architecture | Reason |
| --- | --- | --- |
| Declared overall score on the measured T4 setup | Residual CNN | Highest weighted score: 0.6136. |
| Highest clean CIFAR-100 quality | Residual CNN | Higher top-1 and top-5 accuracy in every seed. |
| Lowest measured T4 latency or highest throughput | Residual CNN | 3.34× lower p50 latency and 1.36× higher training throughput. |
| Lower ECE or higher accuracy under the tested Gaussian noise | Compact ViT | Lower ECE and 7.87-point noise-condition advantage. |
| Lowest peak training memory | Not determined | Resumed-session counters do not support a fair full-training comparison. |
| ImageNet transfer available | Not determined | Full transfer runs remain pending. |

### Unexpected and negative findings

- Near-identical parameter and operation counts produce a large T4 latency difference.
- The ViT reverses the clean ranking under the tested noise, but both absolute corrupted-image accuracies remain low.
- Validation-selected best epochs range from 76 to 100 for the CNN and from 81 to 98 for the ViT, which supports retaining validation-selected checkpoints instead of assuming the final epoch is best.
- Resuming interrupted runs preserves training evidence but resets final-session peak-memory counters, so the current artifacts cannot support a complete peak-training-memory comparison.

### Confidence and remaining uncertainty

Every reported scratch run uses the same clean Git commit, fixed split, software profile, T4 profile, non-truncated evaluation, and 100-epoch protocol. The clean and noise-condition rankings have the same direction in all three seeds. Remaining uncertainty includes the small seed count, one fixed data split, one dataset, one corruption family, one accelerator type, and a shared training recipe that might not optimize either architecture independently. The study reports sample standard deviations but does not claim confidence intervals, hypothesis tests, or equivalence tests.

## Limitations and next research steps

- CIFAR-100 contains small 32×32 images and does not represent every production vision workload.
- The current robustness check covers deterministic Gaussian noise, not the complete CIFAR-100-C corruption suite.
- Estimated MACs and training FLOPs do not replace measured runtime, energy, or accelerator utilization.
- Colab hardware can change across sessions. The aggregator excludes incomparable latency from ranking and refuses to discard a declared hard latency constraint.
- The scratch CUDA, mixed-precision, interruption, checkpoint-resume, and aggregation paths ran on Tesla T4 GPUs. The full transfer path remains unrun.
- Peak accelerator memory uses a final-session scope. Resumed runs prevent a fair full-training peak-memory comparison in the current evidence.
- The shared training recipe improves experimental control but might not be optimal for either architecture.
- The current statistical layer reports seed variation but does not yet implement paired bootstrap intervals or equivalence tests.
- The project does not include model serving, online monitoring, or production deployment.

Potential extensions include data-fraction scaling curves, multiple corruption families, activation and gradient diagnostics, paired statistical tests, multi-GPU training, Pareto-front selection, and deployment profiling.

## Data, sources, and license

- [DATA_USAGE.md](DATA_USAGE.md) documents data access, storage, and publication boundaries.
- [MODEL_CARD.md](MODEL_CARD.md) describes intended use and model limitations.
- [PROJECT_SPEC.md](PROJECT_SPEC.md) contains the complete research protocol.
- [LICENSE](LICENSE) defines the terms for reusing the independently written project code.

Research foundations:

- Yann LeCun, Leon Bottou, Yoshua Bengio, and Patrick Haffner, [“Gradient-Based Learning Applied to Document Recognition”](https://doi.org/10.1109/5.726791), 1998.
- Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun, [“Deep Residual Learning for Image Recognition”](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html), 2016.
- Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun, [“Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification”](https://openaccess.thecvf.com/content_iccv_2015/html/He_Delving_Deep_into_ICCV_2015_paper.html), 2015.
- Alexey Dosovitskiy et al., [“An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale”](https://openreview.net/forum?id=YicbFdNTTy), 2021.
- Dan Hendrycks and Thomas Dietterich, [“Benchmarking Neural Network Robustness to Common Corruptions and Perturbations”](https://openreview.net/forum?id=HJz6tiCqYm), 2019.
- Chuan Guo, Geoff Pleiss, Yu Sun, and Kilian Q. Weinberger, [“On Calibration of Modern Neural Networks”](https://proceedings.mlr.press/v70/guo17a.html), 2017.

## How to run the project

### Install the package

Install Python 3.11 or newer. From the repository root, install the complete training dependencies:

```console
$ python -m pip install -e '.[train]'
```

Install the lightweight decision layer without PyTorch when you only want to validate an existing measured configuration:

```console
$ python -m pip install -e .
```

### Validate an experiment before training

Validate the declared data, model, training, and evaluation fields:

```console
$ vision-model-selector training validate \
    --config configs/training/cifar100_random_init.toml
```

The Colab runner also calculates each candidate's parameter count and forward MACs and stops when the pair violates a declared matching threshold or hard resource constraint.

### Run a network-free local integration test

Run one tiny synthetic candidate to verify the local training loop without downloading data:

```console
$ vision-model-selector training run \
    --config configs/training/synthetic_smoke.toml \
    --candidate smoke-residual-cnn \
    --seed 11 \
    --output-dir /tmp/vision-selector-test \
    --device cpu \
    --resume none
```

Use the synthetic run only as an execution check. Do not report its accuracy as a model result.

### Run the short Colab end-to-end tests

Use [colab_runner.ipynb](notebooks/colab_runner.ipynb) for GPU training:

1. Commit and push the code that you want to train.
2. Open the notebook in Google Colab.
3. In Colab, select **Runtime > Change runtime type > GPU**.
4. In the first notebook cell, enter the exact Git commit SHA in `GIT_REF`.
5. Select `configs/training/cifar100_smoke.toml` in `CONFIG_PATH`.
6. Set `DEVICE = "cuda"`, `DOWNLOAD_DATA = True`, and `RESUME = "none"`.
7. Run cells 1 through 4 in order.
8. After the short scratch test completes, select `configs/training/cifar100_pretrained_smoke.toml` and repeat the procedure.

Cell 4 streams candidate, seed, epoch, final-evaluation, and export progress. The runner does not print every batch, so one epoch can remain quiet while it executes. If you stop the cell, rerun it with the same immutable inputs and `RESUME = "auto"` to continue from the newest completed, checksum-verified Drive checkpoint.

The notebook stores resumable artifacts in your mounted Google Drive. See [notebooks/README.md](notebooks/README.md) for the artifact layout and restart procedure.

Resume only from a full-state `.pt` file that this project created in your trusted local or Google Drive namespace. PyTorch full-state checkpoints can contain pickle data, so do not load an untrusted checkpoint.

### Run the full studies

Use the full configurations only after both short Colab tests succeed:

| Configuration | Purpose | Publishable result |
| --- | --- | --- |
| `configs/training/cifar100_random_init.toml` | Three-seed scratch comparison. | Yes, after all declared runs complete. |
| `configs/training/cifar100_pretrained.toml` | Three-seed transfer comparison. | Yes, as a separate study. |
| `configs/training/cifar100_smoke.toml` | Truncated scratch execution check. | No. |
| `configs/training/cifar100_pretrained_smoke.toml` | Truncated transfer execution check. | No. |
| `configs/training/synthetic_smoke.toml` | Network-free local execution check. | No. |

To run one full scratch candidate outside the notebook, enter:

```console
$ vision-model-selector training run \
    --config configs/training/cifar100_random_init.toml \
    --candidate scratch-residual-cnn \
    --seed 11 \
    --output-dir runs \
    --artifact-dir artifacts \
    --device auto \
    --download \
    --resume auto
```

Run every declared candidate and seed before aggregation.

### Aggregate measurements and create a report

Aggregate only checksum-verified artifacts from one complete study:

```console
$ vision-model-selector training aggregate \
    --config configs/training/cifar100_random_init.toml \
    --runs-dir artifacts \
    --output reports/cifar100-random-init-measured.toml

$ vision-model-selector recommend \
    --config reports/cifar100-random-init-measured.toml \
    --format markdown \
    --output reports/cifar100-random-init-report.md
```

The first command converts per-seed measurements into the selector's measured-candidate format. The second command applies the declared constraints and priorities to create a readable decision report.

### Review the generated artifacts

Use the generated files to inspect a run or trace a reported conclusion back to its source evidence:

| Output | Purpose | Expected location |
| --- | --- | --- |
| `manifest.json` | Records data, model, Git, preprocessing, and environment provenance. | Google Drive run directory. |
| `history.json` | Records per-epoch training and validation measurements. | Google Drive run directory. |
| `metrics.json` | Records final test, corruption, latency, throughput, memory, and compute measurements. | Google Drive run directory. |
| `checkpoint-epoch-*.pt` | Restores a complete interrupted training state. | Google Drive run directory. |
| `best_model.pt` | Contains validation-selected inference weights. | Google Drive or a reviewed GitHub Release. |
| `measured.summary.json` | Preserves aggregate and per-seed evidence. | Google Drive and reviewed project results. |
| `decision-report.md` | Explains the selected model, scores, constraints, and caveats. | GitHub project report. |

### Run the decision layer independently

The repository also includes a lightweight selector with illustrative CIFAR-10 measurements. Validate and render that example without installing PyTorch:

```console
$ vision-model-selector validate --config configs/cifar10_matched.toml
$ vision-model-selector recommend \
    --config configs/cifar10_matched.toml \
    --format markdown \
    --output reports/cifar10-example.md
```

Treat the example measurements as software fixtures, not reproduced benchmark results.
