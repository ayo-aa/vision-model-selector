# Model selection report: cifar100-random-init-controlled-comparison

**Recommendation:** `scratch-residual-cnn` (CNN)

This recommendation applies only to the declared measurements, constraints, and priorities.

## Candidate scores

| Candidate | Architecture | Evidence | Prior | Total | Accuracy | Corruption accuracy | ECE | Latency | Parameters |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| scratch-residual-cnn | cnn | 0.6136 | 0.0000 | 0.6136 | 60.957% | 5.030% | 0.135 | 3.142 ms | 959,452 |
| scratch-compact-vit | vit | 0.5383 | 0.0000 | 0.5383 | 55.617% | 12.903% | 0.118 | 10.495 ms | 955,236 |

## Why

- scratch-residual-cnn has the highest declared-priority score (0.6136).
- Its measured accuracy is 60.957%, corruption accuracy is 5.030%, and ECE is 0.135.
- The score margin over scratch-compact-vit is 0.0753.

## Experiment integrity

- Evaluation fingerprint: `db6ebcb5d1af59e6`
- Split: `cifar100:v1:stratified:seed4771:fraction1:53ff0b1659b048c7`
- Evaluation transforms: `normalize`
- Parameter gap: 0.44% (matched)
- Training-FLOP gap: 0.45% (matched)

## Interpretation boundary

The selector is a transparent weighted baseline, not a learned architecture oracle. These verified repeated-run measurements apply only to the declared dataset, preprocessing, seeds, hardware, constraints, and priorities; they are not universal architecture benchmarks.
