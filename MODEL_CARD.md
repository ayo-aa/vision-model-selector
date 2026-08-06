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
- budget-comparability diagnostics;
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

The checked-in configuration contains illustrative numbers for software testing. No empirical performance claim is made in milestone 1.

