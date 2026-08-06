"""Hard deployment constraints and matched-budget diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .schema import CandidateMeasurement, TaskProfile


@dataclass(frozen=True)
class BudgetComparison:
    parameter_gap_ratio: float
    training_flops_gap_ratio: float
    parameters_matched: bool
    training_flops_matched: bool

    @property
    def fully_matched(self) -> bool:
        return self.parameters_matched and self.training_flops_matched


def _relative_range(values: Iterable[float]) -> float:
    materialized = tuple(values)
    high = max(materialized)
    low = min(materialized)
    return (high - low) / high


def compare_candidate_budgets(
    candidates: tuple[CandidateMeasurement, ...],
    *,
    parameter_tolerance: float,
    training_flops_tolerance: float,
) -> BudgetComparison:
    parameter_gap = _relative_range(float(candidate.parameters) for candidate in candidates)
    flops_gap = _relative_range(candidate.training_flops for candidate in candidates)
    return BudgetComparison(
        parameter_gap_ratio=parameter_gap,
        training_flops_gap_ratio=flops_gap,
        parameters_matched=parameter_gap <= parameter_tolerance,
        training_flops_matched=flops_gap <= training_flops_tolerance,
    )


def budget_violations(candidate: CandidateMeasurement, task: TaskProfile) -> tuple[str, ...]:
    violations: list[str] = []
    if task.max_parameters is not None and candidate.parameters > task.max_parameters:
        violations.append(f"parameters {candidate.parameters:,} exceed limit {task.max_parameters:,}")
    if task.max_training_flops is not None and candidate.training_flops > task.max_training_flops:
        violations.append(
            f"training FLOPs {candidate.training_flops:.3g} exceed limit {task.max_training_flops:.3g}"
        )
    if task.max_latency_ms is not None and candidate.latency_ms > task.max_latency_ms:
        violations.append(f"latency {candidate.latency_ms:.3f} ms exceeds limit {task.max_latency_ms:.3f} ms")
    return tuple(violations)

