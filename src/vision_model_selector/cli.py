"""Command-line interface."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from .budget import compare_candidate_budgets
from .catalog import get_architecture_profile
from .config import load_experiment_config
from .evaluation import evaluation_fingerprint, validate_evaluation_policy
from .initialization import build_variance_trace, variance_for_preset
from .report import render_json, render_markdown
from .schema import Architecture, ConfigError
from .selector import select_model


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vision-model-selector",
        description="Validate and report matched-budget CNN-versus-ViT experiments.",
    )
    subparsers = parser.add_subparsers(dest="command")

    validate = subparsers.add_parser("validate", help="validate an experiment manifest")
    validate.add_argument("--config", required=True, type=Path)

    recommend = subparsers.add_parser("recommend", help="rank eligible measured candidates")
    recommend.add_argument("--config", required=True, type=Path)
    recommend.add_argument("--format", choices=("markdown", "json"), default="markdown")
    recommend.add_argument("--output", type=Path)

    trace = subparsers.add_parser("init-trace", help="calculate idealized ReLU variance propagation")
    trace.add_argument("--fan-in", type=int, required=True)
    trace.add_argument("--depth", type=int, default=10)
    trace_group = trace.add_mutually_exclusive_group()
    trace_group.add_argument("--preset", choices=("shrinking", "he", "stable", "growing"), default="he")
    trace_group.add_argument("--weight-variance", type=float)

    explain = subparsers.add_parser("explain", help="show the evidence checklist for an architecture")
    explain.add_argument("architecture", choices=("cnn", "vit"))
    return parser


def _write_or_print(content: str, output: Path | None) -> None:
    if output is None:
        print(content, end="")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(content, encoding="utf-8")
    print(f"Wrote {output}")


def _validate_command(config_path: Path) -> int:
    config = load_experiment_config(config_path)
    validate_evaluation_policy(config.evaluation)
    budget = compare_candidate_budgets(
        config.candidates,
        parameter_tolerance=config.project.parameter_tolerance,
        training_flops_tolerance=config.project.training_flops_tolerance,
    )
    print(f"Valid: {config.project.name}")
    print(f"Candidates: {len(config.candidates)}")
    print(f"Evaluation fingerprint: {evaluation_fingerprint(config.evaluation)}")
    print(f"Parameters matched: {budget.parameters_matched} (gap {budget.parameter_gap_ratio:.2%})")
    print(f"Training FLOPs matched: {budget.training_flops_matched} (gap {budget.training_flops_gap_ratio:.2%})")
    return 0


def _recommend_command(config_path: Path, output_format: str, output: Path | None) -> int:
    config = load_experiment_config(config_path)
    report = select_model(config)
    content = render_json(report, config) if output_format == "json" else render_markdown(report, config)
    _write_or_print(content, output)
    return 0


def _trace_command(fan_in: int, depth: int, preset: str, weight_variance: float | None) -> int:
    variance = weight_variance if weight_variance is not None else variance_for_preset(fan_in, preset)
    trace = build_variance_trace(fan_in=fan_in, depth=depth, weight_variance=variance)
    print(f"fan_in={trace.fan_in} depth={trace.depth} weight_variance={trace.weight_variance:.8g}")
    print(f"per-layer multiplier={trace.multiplier:.4f} regime={trace.regime}")
    print("layer\tactivation_variance\tgradient_variance")
    for layer, (activation, gradient) in enumerate(
        zip(trace.activation_variances, trace.gradient_variances, strict=True)
    ):
        print(f"{layer}\t{activation:.8g}\t{gradient:.8g}")
    return 0


def _explain_command(architecture: str) -> int:
    profile = get_architecture_profile(Architecture.parse(architecture))
    print(f"Architecture: {profile.architecture.value.upper()}")
    print(f"Inductive bias: {profile.inductive_bias}")
    print("Core blocks: " + ", ".join(profile.core_blocks))
    print("Measure: " + ", ".join(profile.evidence_to_measure))
    print("Risks: " + ", ".join(profile.common_risks))
    print("Initialization: " + profile.initialization_note)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 2
    try:
        if args.command == "validate":
            return _validate_command(args.config)
        if args.command == "recommend":
            return _recommend_command(args.config, args.format, args.output)
        if args.command == "init-trace":
            return _trace_command(args.fan_in, args.depth, args.preset, args.weight_variance)
        if args.command == "explain":
            return _explain_command(args.architecture)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    parser.error(f"unknown command: {args.command}")
    return 2

