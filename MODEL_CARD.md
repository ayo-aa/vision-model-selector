# Model card: baseline vision architecture selector

## Summary

The baseline selector is a deterministic rules-and-score system. It ranks experimentally measured CNN and ViT candidates under user-declared constraints and priorities. It is not a trained machine-learning model.

## Intended use

- structure fair CNN-versus-ViT comparisons;
- catch stochastic evaluation preprocessing;
- reject candidates that exceed deployment constraints;
- make model-choice trade-offs explicit; and
- generate an auditable experiment report.

## Inputs

- task scale and deployment limits;
- priority weights;
- evaluation split and transform metadata; and
- candidate measurements, including uncertainty and seeds.

## Outputs

- selected candidate among eligible entries;
- total and component scores;
- resource-comparability diagnostics;
- evaluation fingerprint; and
- warnings and limitations.

## Decision logic

Quality, robustness, calibration, latency efficiency, and parameter efficiency are mapped to bounded component scores and combined with declared weights. Missing robustness or calibration measurements fail validation rather than being silently imputed. A small data-regime prior may adjust tied or nearly tied candidates; the report always exposes it.

## Limitations

- A weighted sum can hide Pareto trade-offs.
- User-supplied measurements can be wrong, cherry-picked, or incomparable.
- The transform-name guard cannot inspect arbitrary callable behavior.
- Parameter count is not a substitute for measured compute or latency.
- Accuracy standard deviation is not a confidence interval.
- The data-regime prior is a heuristic, not a universal law.
- Results do not transfer automatically across datasets or hardware.

## Out-of-scope use

Do not use the selector as the sole basis for safety-critical, medical, surveillance, employment, or other high-impact decisions. It evaluates architecture candidates, not dataset legitimacy, social impact, or downstream human risk.

## Evaluation status

The repository keeps the illustrative CIFAR-10 configuration for software testing and labels it accordingly. It also includes verified aggregate evidence from the completed three-seed CIFAR-100 random-initialization study. Under the declared priorities and Tesla T4 measurements, the selector recommends the residual CNN; the README and report preserve the clean-accuracy, Gaussian-noise, ECE, and hardware boundaries. The full ImageNet-transfer study remains pending.

## CIFAR-100 training subsystem

The repository includes a CIFAR-100 training subsystem. It can train a
parameter/compute-matched custom residual CNN and custom ViT from
random initialization, and it defines a separate ImageNet-transfer study. The
two studies answer different questions and their leaderboards must not be
combined.

The scratch pair is approximately 0.96M parameters each and matches estimated
forward MACs within 0.5%. The ViT implements its own Q/K/V projections, scaled
dot-product attention, head reshape/merge, MLP, normalization, and residual
connections. Checked-in short-test outputs are not performance claims; only
completed, fingerprinted multi-seed runs support the reported scratch result.

Additional limitations include Colab's variable hardware and session lifetime,
the gap between estimated MACs and measured runtime, CIFAR-100's low image
resolution, and the fact that Gaussian-noise evaluation is not yet a complete
corruption benchmark. Mixed-hardware latency is excluded from aggregate rankings
rather than treated as comparable evidence.
