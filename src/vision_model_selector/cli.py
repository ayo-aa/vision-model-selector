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

    training = subparsers.add_parser(
        "training",
        help="validate, train, resume, and aggregate optional PyTorch experiments",
    )
    training_subparsers = training.add_subparsers(dest="training_command")

    training_validate = training_subparsers.add_parser(
        "validate", help="validate an M2 training plan without downloading data"
    )
    training_validate.add_argument("--config", required=True, type=Path)

    training_budget = training_subparsers.add_parser(
        "budget", help="profile candidate parameter and forward-compute budgets"
    )
    training_budget.add_argument("--config", required=True, type=Path)

    training_run = training_subparsers.add_parser(
        "run", help="train or resume one declared candidate and seed"
    )
    training_run.add_argument("--config", required=True, type=Path)
    training_run.add_argument("--candidate", required=True)
    training_run.add_argument("--seed", required=True, type=int)
    training_run.add_argument("--output-dir", required=True, type=Path)
    training_run.add_argument("--artifact-dir", type=Path)
    training_run.add_argument(
        "--resume",
        default="auto",
        help="auto, none, or a trusted checkpoint path created by this project",
    )
    training_run.add_argument(
        "--force-resume",
        action="store_true",
        help="allow only a Git-commit mismatch; model/config/split checks remain strict",
    )
    training_run.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"))
    training_run.add_argument("--download", action="store_true")

    training_aggregate = training_subparsers.add_parser(
        "aggregate", help="aggregate completed seeds into a measured selector TOML"
    )
    training_aggregate.add_argument("--config", required=True, type=Path)
    training_aggregate.add_argument("--runs-dir", required=True, type=Path)
    training_aggregate.add_argument("--output", required=True, type=Path)

    training_export = training_subparsers.add_parser(
        "export", help="export a small checkpoint-free result bundle"
    )
    training_export.add_argument("--run-dir", required=True, type=Path)
    training_export.add_argument("--output", required=True, type=Path)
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


def _training_validate_command(config_path: Path) -> int:
    from .training_config import load_training_plan

    plan = load_training_plan(config_path)
    print(f"Valid training plan: {plan.experiment.name}")
    print(f"Dataset: {plan.data.name} ({plan.data.active_train_samples:,} active training examples)")
    print("Candidates: " + ", ".join(model.name for model in plan.models))
    print(f"Configuration fingerprint: {plan.fingerprint}")
    return 0


def _training_budget_command(config_path: Path) -> int:
    from .torch_budget import estimate_forward_macs, estimated_training_flops
    from .torch_models import build_torch_model
    from .torch_pretrained import build_transfer_architecture_for_budget
    from .training_config import load_training_plan

    plan = load_training_plan(config_path)
    budgets = []
    violations: list[str] = []
    examples_per_epoch = plan.data.active_train_samples
    if plan.training.max_train_batches is not None:
        examples_per_epoch = min(
            examples_per_epoch,
            plan.training.max_train_batches * plan.training.batch_size,
        )
    planned_examples = examples_per_epoch * plan.training.epochs
    for candidate in plan.models:
        input_size = candidate.input_size or plan.data.image_size
        if candidate.provider == "custom":
            model = build_torch_model(
                candidate,
                channels=plan.data.channels,
                classes=plan.data.classes,
                image_size=input_size,
            )
        else:
            model = build_transfer_architecture_for_budget(
                candidate,
                channels=plan.data.channels,
                classes=plan.data.classes,
            )
        budget = estimate_forward_macs(
            model,
            channels=plan.data.channels,
            image_size=input_size,
        )
        planned_flops = estimated_training_flops(budget.forward_macs, planned_examples)
        budgets.append((candidate, budget, planned_flops))
        print(
            f"{candidate.name}: parameters={budget.parameters:,} "
            f"forward_MACs={budget.forward_macs:,} "
            f"planned_training_FLOPs={planned_flops:,} input={input_size}x{input_size}"
        )
        if (
            plan.selection.max_parameters is not None
            and budget.parameters > plan.selection.max_parameters
        ):
            violations.append(
                f"{candidate.name} exceeds max_parameters ({budget.parameters:,} > "
                f"{plan.selection.max_parameters:,})"
            )
        if (
            plan.selection.max_training_flops is not None
            and planned_flops > plan.selection.max_training_flops
        ):
            violations.append(
                f"{candidate.name} exceeds max_training_flops ({planned_flops:,} > "
                f"{plan.selection.max_training_flops:,.0f})"
            )

    parameter_values = [budget.parameters for _, budget, _ in budgets]
    compute_values = [budget.forward_macs for _, budget, _ in budgets]
    parameter_gap = (max(parameter_values) - min(parameter_values)) / max(parameter_values)
    compute_gap = (max(compute_values) - min(compute_values)) / max(compute_values)
    print(
        f"Parameter gap: {parameter_gap:.2%} "
        f"({'matched' if parameter_gap <= plan.selection.parameter_tolerance else 'not matched'})"
    )
    print(
        f"Forward-MAC gap: {compute_gap:.2%} "
        f"({'matched' if compute_gap <= plan.selection.training_flops_tolerance else 'not matched'})"
    )
    if parameter_gap > plan.selection.parameter_tolerance:
        violations.append(
            f"parameter gap {parameter_gap:.2%} exceeds "
            f"{plan.selection.parameter_tolerance:.2%}"
        )
    if compute_gap > plan.selection.training_flops_tolerance:
        violations.append(
            f"forward-MAC gap {compute_gap:.2%} exceeds "
            f"{plan.selection.training_flops_tolerance:.2%}"
        )
    if violations:
        raise ConfigError("budget preflight failed: " + "; ".join(violations))
    return 0


def _training_run_command(args: argparse.Namespace) -> int:
    from .torch_training import run_training
    from .training_config import load_training_plan

    plan = load_training_plan(args.config)
    resume = "none" if args.resume in {"never", "none"} else args.resume
    run_dir = run_training(
        plan,
        candidate_name=args.candidate,
        seed=args.seed,
        output_dir=args.output_dir,
        artifact_dir=args.artifact_dir,
        device_override=args.device,
        download=args.download,
        resume=resume,
        force_resume=args.force_resume,
        progress=lambda message: print(message, flush=True),
    )
    print(f"Completed run: {run_dir}")
    return 0


def _training_aggregate_command(config_path: Path, runs_dir: Path, output: Path) -> int:
    from .training_aggregate import aggregate_runs
    from .training_config import load_training_plan

    if output.suffix.lower() != ".toml":
        raise ConfigError("training aggregate output must use a .toml extension")
    result = aggregate_runs(load_training_plan(config_path), runs_dir=runs_dir, output=output)
    print(f"Wrote measured selector manifest: {result}")
    return 0


def _training_export_command(run_dir: Path, output: Path) -> int:
    from .torch_artifacts import (
        atomic_write_json,
        export_result_bundle,
        find_completed_run,
    )

    if output.suffix.lower() == ".json":
        completed = find_completed_run(run_dir)
        atomic_write_json(
            output,
            {"metrics": completed.metrics, "manifest": completed.manifest},
        )
        result = output
    else:
        result = export_result_bundle(run_dir, output)
    print(f"Wrote result bundle: {result}")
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
        if args.command == "training":
            if args.training_command is None:
                print(
                    "training requires one of: validate, budget, run, aggregate, export",
                    file=sys.stderr,
                )
                return 2
            if args.training_command == "validate":
                return _training_validate_command(args.config)
            if args.training_command == "budget":
                return _training_budget_command(args.config)
            if args.training_command == "run":
                return _training_run_command(args)
            if args.training_command == "aggregate":
                return _training_aggregate_command(args.config, args.runs_dir, args.output)
            if args.training_command == "export":
                return _training_export_command(args.run_dir, args.output)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    except ImportError as exc:
        print(f"Dependency error: {exc}", file=sys.stderr)
        return 2
    parser.error(f"unknown command: {args.command}")
    return 2
