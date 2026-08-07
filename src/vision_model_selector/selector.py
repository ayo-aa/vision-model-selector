"""Transparent multi-objective selection for measured vision candidates."""

from __future__ import annotations

from dataclasses import dataclass
from math import log10

from .budget import BudgetComparison, budget_violations, compare_candidate_budgets
from .catalog import get_architecture_profile
from .evaluation import evaluation_fingerprint, validate_evaluation_policy
from .schema import Architecture, CandidateMeasurement, ConfigError, ExperimentConfig


@dataclass(frozen=True)
class CandidateScore:
    name: str
    architecture: Architecture
    quality: float
    robustness: float
    calibration: float
    latency: float
    model_size: float
    weighted_evidence: float
    architecture_prior: float
    total: float


@dataclass(frozen=True)
class ExcludedCandidate:
    name: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class SelectionReport:
    project_name: str
    selected_name: str
    selected_architecture: Architecture
    evaluation_fingerprint: str
    budget: BudgetComparison
    scores: tuple[CandidateScore, ...]
    excluded: tuple[ExcludedCandidate, ...]
    reasons: tuple[str, ...]
    warnings: tuple[str, ...]


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def _architecture_prior(candidate: CandidateMeasurement, config: ExperimentConfig) -> float:
    """Return a small, disclosed heuristic that cannot dominate measurements."""

    strength = config.project.architecture_prior_strength
    if strength == 0:
        return 0.0

    examples_per_class = config.task.examples_per_class
    # Approximately -1 below 1k examples/class and +1 above 10k.
    data_signal = max(-1.0, min(1.0, (log10(examples_per_class) - 3.5) / 0.5))
    augmentation = config.task.augmentation_strength

    if candidate.architecture is Architecture.CNN:
        return strength * max(0.0, -data_signal) * (1.0 - 0.25 * augmentation)
    return strength * max(0.0, data_signal) * (0.5 + 0.5 * augmentation)


def _score_candidates(
    candidates: tuple[CandidateMeasurement, ...], config: ExperimentConfig
) -> tuple[CandidateScore, ...]:
    best_latency = min(candidate.latency_ms for candidate in candidates)
    smallest_model = min(candidate.parameters for candidate in candidates)
    weights = config.priorities

    scores: list[CandidateScore] = []
    for candidate in candidates:
        quality = _clamp(candidate.accuracy)
        robustness = _clamp(candidate.corruption_accuracy)
        calibration = _clamp(1.0 - candidate.ece)
        latency = _clamp(best_latency / candidate.latency_ms)
        model_size = _clamp(smallest_model / candidate.parameters)
        evidence = (
            weights.quality * quality
            + weights.robustness * robustness
            + weights.calibration * calibration
            + weights.latency * latency
            + weights.model_size * model_size
        )
        prior = _architecture_prior(candidate, config)
        scores.append(
            CandidateScore(
                name=candidate.name,
                architecture=candidate.architecture,
                quality=quality,
                robustness=robustness,
                calibration=calibration,
                latency=latency,
                model_size=model_size,
                weighted_evidence=evidence,
                architecture_prior=prior,
                total=evidence + prior,
            )
        )
    return tuple(sorted(scores, key=lambda item: (-item.total, item.name)))


def _candidate_by_name(config: ExperimentConfig, name: str) -> CandidateMeasurement:
    return next(candidate for candidate in config.candidates if candidate.name == name)


def select_model(config: ExperimentConfig) -> SelectionReport:
    validate_evaluation_policy(config.evaluation)

    excluded: list[ExcludedCandidate] = []
    eligible: list[CandidateMeasurement] = []
    for candidate in config.candidates:
        violations = budget_violations(candidate, config.task)
        if violations:
            excluded.append(ExcludedCandidate(candidate.name, violations))
        else:
            eligible.append(candidate)
    if not eligible:
        raise ConfigError("all candidates violate hard task constraints")

    eligible_tuple = tuple(eligible)
    budget = compare_candidate_budgets(
        eligible_tuple,
        parameter_tolerance=config.project.parameter_tolerance,
        training_flops_tolerance=config.project.training_flops_tolerance,
    )
    scores = _score_candidates(eligible_tuple, config)
    winner_score = scores[0]
    winner = _candidate_by_name(config, winner_score.name)

    reasons = [
        f"{winner.name} has the highest declared-priority score ({winner_score.total:.4f}).",
        f"Its measured accuracy is {winner.accuracy:.3%}, corruption accuracy is "
        f"{winner.corruption_accuracy:.3%}, and ECE is {winner.ece:.3f}.",
    ]
    if winner_score.architecture_prior > 0:
        reasons.append(
            "The disclosed architecture prior contributed "
            f"{winner_score.architecture_prior:.4f} to the total score: "
            f"{get_architecture_profile(winner.architecture).inductive_bias}"
        )
    if len(scores) > 1:
        runner_score = scores[1]
        delta = winner_score.total - runner_score.total
        reasons.append(f"The score margin over {runner_score.name} is {delta:.4f}.")

    warnings: list[str] = []
    if not budget.parameters_matched:
        warnings.append(
            f"Candidate parameter counts differ by {budget.parameter_gap_ratio:.1%}, beyond the "
            f"{config.project.parameter_tolerance:.1%} tolerance."
        )
    if not budget.training_flops_matched:
        warnings.append(
            f"Candidate training FLOPs differ by {budget.training_flops_gap_ratio:.1%}, beyond the "
            f"{config.project.training_flops_tolerance:.1%} tolerance."
        )
    for candidate in eligible_tuple:
        if len(candidate.seeds) < 3:
            warnings.append(f"{candidate.name} has fewer than three recorded seeds.")
    if len(scores) > 1:
        runner = _candidate_by_name(config, scores[1].name)
        winner_low, winner_high = winner.accuracy - winner.accuracy_std, winner.accuracy + winner.accuracy_std
        runner_low, runner_high = runner.accuracy - runner.accuracy_std, runner.accuracy + runner.accuracy_std
        if max(winner_low, runner_low) <= min(winner_high, runner_high):
            warnings.append(
                "The top two accuracy mean±standard-deviation intervals overlap; treat a small quality "
                "difference as inconclusive."
            )
    if any(score.architecture_prior > 0 for score in scores):
        warnings.append(
            "A small disclosed data-regime prior affected at least one score; set "
            "project.architecture_prior_strength = 0 for a measurement-only ranking."
        )

    return SelectionReport(
        project_name=config.project.name,
        selected_name=winner.name,
        selected_architecture=winner.architecture,
        evaluation_fingerprint=evaluation_fingerprint(config.evaluation),
        budget=budget,
        scores=scores,
        excluded=tuple(excluded),
        reasons=tuple(reasons),
        warnings=tuple(warnings),
    )
