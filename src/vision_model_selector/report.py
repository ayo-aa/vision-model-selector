"""Serialize selection results for people and machines."""

from __future__ import annotations

import json
from typing import Any

from .schema import ExperimentConfig
from .selector import SelectionReport


def _interpretation_notice(config: ExperimentConfig) -> str:
    aggregated = all(
        len(candidate.seeds) >= 3
        and candidate.notes.startswith("Aggregated from ")
        for candidate in config.candidates
    )
    if aggregated:
        return (
            "These verified repeated-run measurements apply only to the declared "
            "dataset, preprocessing, seeds, hardware, constraints, and priorities; "
            "they are not universal architecture benchmarks."
        )
    return (
        "These measurements may be illustrative. Verify their provenance before "
        "treating them as empirical claims."
    )


def report_to_dict(report: SelectionReport, config: ExperimentConfig) -> dict[str, Any]:
    return {
        "project": report.project_name,
        "selected": {
            "name": report.selected_name,
            "architecture": report.selected_architecture.value,
        },
        "evaluation": {
            "fingerprint": report.evaluation_fingerprint,
            "split_id": config.evaluation.split_id,
            "seed": config.evaluation.seed,
            "eval_transforms": list(config.evaluation.eval_transforms),
        },
        "budget": {
            "parameter_gap_ratio": report.budget.parameter_gap_ratio,
            "training_flops_gap_ratio": report.budget.training_flops_gap_ratio,
            "parameters_matched": report.budget.parameters_matched,
            "training_flops_matched": report.budget.training_flops_matched,
            "fully_matched": report.budget.fully_matched,
        },
        "scores": [
            {
                "name": score.name,
                "architecture": score.architecture.value,
                "quality": score.quality,
                "robustness": score.robustness,
                "calibration": score.calibration,
                "latency": score.latency,
                "model_size": score.model_size,
                "weighted_evidence": score.weighted_evidence,
                "architecture_prior": score.architecture_prior,
                "total": score.total,
            }
            for score in report.scores
        ],
        "excluded": [
            {"name": candidate.name, "reasons": list(candidate.reasons)} for candidate in report.excluded
        ],
        "reasons": list(report.reasons),
        "warnings": list(report.warnings),
        "notice": _interpretation_notice(config),
    }


def render_json(report: SelectionReport, config: ExperimentConfig) -> str:
    return json.dumps(report_to_dict(report, config), indent=2, sort_keys=True) + "\n"


def render_markdown(report: SelectionReport, config: ExperimentConfig) -> str:
    lines = [
        f"# Model selection report: {report.project_name}",
        "",
        f"**Recommendation:** `{report.selected_name}` ({report.selected_architecture.value.upper()})",
        "",
        "This recommendation applies only to the declared measurements, constraints, and priorities.",
        "",
        "## Candidate scores",
        "",
        "| Candidate | Architecture | Evidence | Prior | Total | Accuracy | Corruption accuracy | ECE | Latency | Parameters |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    candidates = {candidate.name: candidate for candidate in config.candidates}
    for score in report.scores:
        candidate = candidates[score.name]
        lines.append(
            f"| {score.name} | {score.architecture.value} | {score.weighted_evidence:.4f} | "
            f"{score.architecture_prior:.4f} | {score.total:.4f} | {candidate.accuracy:.3%} | "
            f"{candidate.corruption_accuracy:.3%} | {candidate.ece:.3f} | "
            f"{candidate.latency_ms:.3f} ms | {candidate.parameters:,} |"
        )

    lines.extend(
        [
            "",
            "## Why",
            "",
            *(f"- {reason}" for reason in report.reasons),
            "",
            "## Experiment integrity",
            "",
            f"- Evaluation fingerprint: `{report.evaluation_fingerprint}`",
            f"- Split: `{config.evaluation.split_id}`",
            f"- Evaluation transforms: `{', '.join(config.evaluation.eval_transforms) or 'none'}`",
            f"- Parameter gap: {report.budget.parameter_gap_ratio:.2%} "
            f"({'matched' if report.budget.parameters_matched else 'not matched'})",
            f"- Training-FLOP gap: {report.budget.training_flops_gap_ratio:.2%} "
            f"({'matched' if report.budget.training_flops_matched else 'not matched'})",
        ]
    )

    if report.excluded:
        lines.extend(["", "## Excluded candidates", ""])
        for candidate in report.excluded:
            lines.append(f"- `{candidate.name}`: {'; '.join(candidate.reasons)}")
    if report.warnings:
        lines.extend(["", "## Warnings", "", *(f"- {warning}" for warning in report.warnings)])

    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "The selector is a transparent weighted baseline, not a learned architecture oracle. "
            + _interpretation_notice(config),
            "",
        ]
    )
    return "\n".join(lines)
