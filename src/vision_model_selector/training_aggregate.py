"""Aggregate completed, provenance-compatible training runs."""

from __future__ import annotations

import json
import math
import os
import statistics
from pathlib import Path
from typing import Any

from .config import load_experiment_config
from .evaluation import validate_evaluation_policy
from .schema import ConfigError
from .torch_artifacts import atomic_write_json, validate_completed_run
from .training_config import TrainingExperimentPlan, pretrained_identity


def _read_json(path: Path, *, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"{label} is missing beside a run: {path}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"could not read {label} {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ConfigError(f"{label} must be a JSON object: {path}")
    return payload


def _load_metrics(
    runs_dir: Path,
    *,
    experiment: str,
    config_fingerprint: str,
) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    for path in sorted(runs_dir.rglob("metrics.json")):
        run_dir = path.parent
        metrics = _read_json(path, label="run metrics")
        if (
            metrics.get("experiment") != experiment
            or metrics.get("config_fingerprint") != config_fingerprint
        ):
            continue
        completed = validate_completed_run(run_dir, require_ready=True)
        metrics = completed.metrics
        _validate_metrics(metrics, path=path)
        metrics["_path"] = str(path)
        metrics["_manifest"] = completed.manifest
        payloads.append(metrics)
    if not payloads:
        raise ConfigError(f"no metrics.json files found under {runs_dir}")
    return payloads


def _hardware_key(payload: dict[str, Any]) -> tuple[Any, ...]:
    environment = payload.get("hardware_fingerprint", {})
    accelerator = environment.get("accelerator", {})
    return (
        accelerator.get("type"),
        accelerator.get("name"),
        environment.get("torch"),
        accelerator.get("cuda"),
    )


def _toml_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _toml_int_array(values: list[int] | tuple[int, ...]) -> str:
    return "[" + ", ".join(str(value) for value in values) + "]"


def _toml_string_array(values: list[str] | tuple[str, ...]) -> str:
    return "[" + ", ".join(_toml_string(value) for value in values) + "]"


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{name} must be a JSON object")
    return value


def _finite_metric(
    value: Any,
    name: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ConfigError(f"{name} must be numeric")
    resolved = float(value)
    if not math.isfinite(resolved):
        raise ConfigError(f"{name} must be finite")
    if minimum is not None and resolved < minimum:
        raise ConfigError(f"{name} must be at least {minimum}")
    if maximum is not None and resolved > maximum:
        raise ConfigError(f"{name} must be at most {maximum}")
    return resolved


def _validate_metrics(metrics: dict[str, Any], *, path: Path) -> None:
    context = f"run metrics {path}"
    parameters = metrics.get("parameters")
    if not isinstance(parameters, int) or isinstance(parameters, bool) or parameters <= 0:
        raise ConfigError(f"{context}.parameters must be a positive integer")
    seed = metrics.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ConfigError(f"{context}.seed must be a non-negative integer")
    for flag in ("training_truncated", "evaluation_truncated"):
        if not isinstance(metrics.get(flag), bool):
            raise ConfigError(f"{context}.{flag} must be a boolean")

    _finite_metric(
        metrics.get("training_flops_estimate"),
        f"{context}.training_flops_estimate",
        minimum=0.0,
    )
    test = _mapping(metrics.get("test"), f"{context}.test")
    corruption = _mapping(metrics.get("corruption"), f"{context}.corruption")
    _finite_metric(
        test.get("top1_accuracy"),
        f"{context}.test.top1_accuracy",
        minimum=0.0,
        maximum=1.0,
    )
    _finite_metric(
        test.get("ece"),
        f"{context}.test.ece",
        minimum=0.0,
        maximum=1.0,
    )
    _finite_metric(
        corruption.get("top1_accuracy"),
        f"{context}.corruption.top1_accuracy",
        minimum=0.0,
        maximum=1.0,
    )

    latency = _mapping(metrics.get("latency"), f"{context}.latency")
    p50 = _finite_metric(
        latency.get("p50_ms"),
        f"{context}.latency.p50_ms",
        minimum=0.0,
    )
    p95 = _finite_metric(
        latency.get("p95_ms"),
        f"{context}.latency.p95_ms",
        minimum=0.0,
    )
    if p95 < p50:
        raise ConfigError(f"{context}.latency.p95_ms cannot be below p50_ms")
    if latency.get("scope") != "post_dataset_tensor_transfer_adapter_and_model_forward":
        raise ConfigError(f"{context}.latency has an unknown measurement scope")

    throughput = _mapping(metrics.get("throughput"), f"{context}.throughput")
    if _finite_metric(
        throughput.get("examples_per_second"),
        f"{context}.throughput.examples_per_second",
        minimum=0.0,
    ) <= 0.0:
        raise ConfigError(f"{context}.throughput.examples_per_second must be positive")
    if _finite_metric(
        throughput.get("seconds"),
        f"{context}.throughput.seconds",
        minimum=0.0,
    ) <= 0.0:
        raise ConfigError(f"{context}.throughput.seconds must be positive")
    examples = throughput.get("examples")
    if not isinstance(examples, int) or isinstance(examples, bool) or examples <= 0:
        raise ConfigError(f"{context}.throughput.examples must be a positive integer")


def _validate_transfer_provenance(
    provenance: dict[str, Any],
    *,
    model_name: str,
    model_id: str | None,
) -> None:
    expected_strings = {
        "provider_version": "1.0.28",
        "model_id": model_id,
        "weights": "model-card-default",
        "pretraining_dataset": "ImageNet-1K",
    }
    for field, expected in expected_strings.items():
        value = provenance.get(field)
        if not isinstance(value, str) or not value or value != expected:
            raise ConfigError(
                f"{model_name} transfer provenance has invalid {field}: {value!r}"
            )
    for field in ("implementation", "source", "license"):
        value = provenance.get(field)
        if not isinstance(value, str) or not value:
            raise ConfigError(f"{model_name} transfer provenance is missing {field}")
    digest = provenance.get("source_state_sha256")
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
    ):
        raise ConfigError(
            f"{model_name} transfer provenance has an invalid source_state_sha256"
        )
    if not isinstance(provenance.get("custom_checkpoint_mapping"), bool):
        raise ConfigError(
            f"{model_name} transfer provenance is missing custom_checkpoint_mapping"
        )


def _derived_augmentation_strength(contract: dict[str, Any]) -> float:
    """Derive an honest presence signal instead of inventing a continuous severity."""

    train_transforms = [str(item) for item in contract.get("train_transforms", [])]
    eval_transforms = {str(item) for item in contract.get("eval_transforms", [])}
    # Transform names prove whether training-only augmentation was used, but do
    # not support a calibrated continuous severity. Preserve that distinction.
    return float(any(transform not in eval_transforms for transform in train_transforms))


def _ranking_priorities(plan: TrainingExperimentPlan, *, latency_comparable: bool) -> dict[str, float]:
    priorities = plan.priorities.as_dict()
    if latency_comparable:
        return priorities
    remaining = 1.0 - priorities["latency"]
    if remaining <= 0:
        raise ConfigError("latency is the only ranking priority but run hardware is mixed")
    return {
        name: (0.0 if name == "latency" else value / remaining)
        for name, value in priorities.items()
    }


def aggregate_runs(
    plan: TrainingExperimentPlan,
    *,
    runs_dir: Path,
    output: Path,
) -> Path:
    metrics = _load_metrics(
        runs_dir,
        experiment=plan.experiment.name,
        config_fingerprint=plan.fingerprint,
    )
    if not metrics:
        raise ConfigError("no completed runs match the requested experiment/config fingerprint")
    if (
        plan.training.max_train_batches is not None
        or plan.training.max_eval_batches is not None
        or any(
            item.get("training_truncated") or item.get("evaluation_truncated")
            for item in metrics
        )
    ):
        raise ConfigError(
            "truncated smoke metrics cannot be published as a measured selector manifest"
        )
    if len(plan.experiment.seeds) < 3:
        raise ConfigError("publishable measured studies require at least three declared seeds")

    split_ids = {item.get("split_id") for item in metrics}
    if None in split_ids or len(split_ids) != 1:
        raise ConfigError("completed runs use different dataset split fingerprints")
    git_commits = {item.get("git_commit") for item in metrics}
    if None in git_commits or len(git_commits) != 1:
        raise ConfigError("completed runs must come from one recorded Git commit")
    if any(item["_manifest"].get("git", {}).get("dirty") is not False for item in metrics):
        raise ConfigError("publishable aggregates require runs from a clean Git checkout")
    software_profiles = {
        (
            session.get("python"),
            session.get("torch"),
            session.get("torchvision"),
        )
        for item in metrics
        for session in (
            item.get("training_sessions")
            or [item.get("hardware_fingerprint", {})]
        )
    }
    if len(software_profiles) != 1:
        raise ConfigError(
            "completed runs used different Python/PyTorch/torchvision environments"
        )
    provider_versions = {
        item.get("pretrained", {}).get("provider_version")
        for item in metrics
        if item.get("pretrained", {}).get("provider") != "custom"
    }
    if len(provider_versions) > 1:
        raise ConfigError("transfer runs used different pretrained-provider versions")

    contracts = {_canonical(item.get("evaluation_contract")) for item in metrics}
    if len(contracts) != 1:
        raise ConfigError("completed runs use different evaluation preprocessing contracts")
    contract = metrics[0].get("evaluation_contract")
    if not isinstance(contract, dict):
        raise ConfigError("completed runs are missing an evaluation preprocessing contract")
    expected_input_sizes = {
        model.input_size or plan.data.image_size for model in plan.models
    }
    if len(expected_input_sizes) != 1 or contract.get("model_input_size") not in expected_input_sizes:
        raise ConfigError("run preprocessing does not match the training plan input size")
    if contract.get("channels") != plan.data.channels:
        raise ConfigError("run preprocessing does not match the training plan channels")
    if not isinstance(contract.get("train_transforms"), list) or not isinstance(
        contract.get("eval_transforms"), list
    ):
        raise ConfigError("run preprocessing contract must list train and eval transforms")

    corruption_contracts = {
        _canonical(item.get("_manifest", {}).get("dataset", {}).get("corruption"))
        for item in metrics
    }
    if len(corruption_contracts) != 1:
        raise ConfigError("completed runs use different corruption evaluation contracts")
    corruption_contract = metrics[0].get("_manifest", {}).get("dataset", {}).get(
        "corruption"
    )
    if not isinstance(corruption_contract, dict):
        raise ConfigError("completed runs are missing their corruption evaluation contract")
    if corruption_contract.get("name") != "deterministic_gaussian_noise":
        raise ConfigError("completed runs use an unsupported corruption evaluation")
    _finite_metric(
        corruption_contract.get("severity_pixel_std"),
        "corruption.severity_pixel_std",
        minimum=0.0,
        maximum=1.0,
    )
    clamp = corruption_contract.get("clamp")
    if clamp != [0.0, 1.0] and clamp != (0.0, 1.0):
        raise ConfigError("corruption.clamp must be [0.0, 1.0]")
    corruption_label = (
        "deterministic_gaussian_noise"
        f"(pixel_std={float(corruption_contract['severity_pixel_std']):.6g}, clamp=[0,1])"
    )

    hardware = {_hardware_key(item) for item in metrics}
    latency_comparable = len(hardware) == 1
    if not latency_comparable and plan.selection.max_latency_ms is not None:
        raise ConfigError(
            "a hard max_latency_ms cannot be enforced across incomparable latency hardware"
        )
    priorities = _ranking_priorities(plan, latency_comparable=latency_comparable)

    candidates: list[dict[str, Any]] = []
    for model in plan.models:
        runs = [item for item in metrics if item.get("candidate") == model.name]
        seeds = tuple(sorted(int(item["seed"]) for item in runs))
        if seeds != tuple(sorted(plan.experiment.seeds)):
            raise ConfigError(
                f"{model.name} completed seeds {seeds}; expected {tuple(sorted(plan.experiment.seeds))}"
            )
        if any(item.get("architecture") != model.architecture.value for item in runs):
            raise ConfigError(f"{model.name} run architecture does not match the training plan")
        signatures = {item.get("model_signature") for item in runs}
        parameters = {int(item["parameters"]) for item in runs}
        pretrained_sources = {
            _canonical(pretrained_identity(item.get("pretrained", {})))
            for item in runs
        }
        if len(signatures) != 1 or len(parameters) != 1:
            raise ConfigError(f"{model.name} runs do not share one model signature")
        if len(pretrained_sources) != 1:
            raise ConfigError(f"{model.name} runs do not share one pretrained-weight provenance")
        for item in runs:
            provenance = item.get("pretrained", {})
            if model.provider == "custom" and (
                provenance.get("provider") != "custom"
                or provenance.get("pretrained") is not False
            ):
                raise ConfigError(f"{model.name} run provenance does not describe a custom model")
            if model.provider == "timm" and (
                provenance.get("provider") != "timm"
                or provenance.get("pretrained") is not True
                or provenance.get("model_id") != model.model_id
            ):
                raise ConfigError(f"{model.name} run provenance does not match its timm model_id")
            if model.provider == "timm":
                _validate_transfer_provenance(
                    provenance,
                    model_name=model.name,
                    model_id=model.model_id,
                )

        canonical_pretrained = pretrained_identity(runs[0].get("pretrained", {}))
        per_seed_metrics = [
            {
                key: value
                for key, value in item.items()
                if not key.startswith("_")
            }
            for item in sorted(runs, key=lambda payload: int(payload["seed"]))
        ]

        accuracies = [float(item["test"]["top1_accuracy"]) for item in runs]
        accuracy_std = statistics.stdev(accuracies) if len(accuracies) > 1 else 0.0
        latency_note = (
            "latency included from one hardware/software profile"
            if latency_comparable
            else "latency is descriptive only and excluded from ranking because hardware differed"
        )
        candidates.append(
            {
                "name": model.name,
                "architecture": model.architecture.value,
                "parameters": parameters.pop(),
                "training_flops": statistics.mean(
                    float(item["training_flops_estimate"]) for item in runs
                ),
                "latency_ms": statistics.mean(float(item["latency"]["p50_ms"]) for item in runs),
                "accuracy": statistics.mean(accuracies),
                "accuracy_std": accuracy_std,
                "corruption_accuracy": statistics.mean(
                    float(item["corruption"]["top1_accuracy"]) for item in runs
                ),
                "ece": statistics.mean(float(item["test"]["ece"]) for item in runs),
                "throughput_examples_per_second": statistics.mean(
                    float(item["throughput"]["examples_per_second"])
                    for item in runs
                ),
                "seeds": seeds,
                "pretrained": canonical_pretrained,
                "per_seed_metrics": per_seed_metrics,
                "notes": (
                    f"Aggregated from {len(runs)} completed runs; "
                    f"config={plan.fingerprint}; model={next(iter(signatures))}; "
                    f"corruption={corruption_label}; "
                    "latency scope=post-dataset tensor transfer, model adapter, and "
                    f"model forward; {latency_note}"
                ),
            }
        )

    model_input_size = int(contract["model_input_size"])
    train_transforms = [str(item) for item in contract["train_transforms"]]
    eval_transforms = [str(item) for item in contract["eval_transforms"]]
    lines = [
        "[project]",
        f"name = {_toml_string(plan.experiment.name + '-measured')}",
        f"parameter_tolerance = {plan.selection.parameter_tolerance}",
        f"training_flops_tolerance = {plan.selection.training_flops_tolerance}",
        f"architecture_prior_strength = {plan.selection.architecture_prior_strength}",
        "",
        "[task]",
        f"training_examples = {plan.data.active_train_samples}",
        f"classes = {plan.data.classes}",
        f"image_height = {model_input_size}",
        f"image_width = {model_input_size}",
        f"channels = {plan.data.channels}",
    ]
    if plan.selection.max_parameters is not None:
        lines.append(f"max_parameters = {plan.selection.max_parameters}")
    if plan.selection.max_training_flops is not None:
        lines.append(f"max_training_flops = {plan.selection.max_training_flops}")
    if latency_comparable and plan.selection.max_latency_ms is not None:
        lines.append(f"max_latency_ms = {plan.selection.max_latency_ms}")
    lines.extend(
        [
            f"augmentation_strength = {_derived_augmentation_strength(contract):.12g}",
            "",
            "[priorities]",
            f"quality = {priorities['quality']:.12g}",
            f"robustness = {priorities['robustness']:.12g}",
            f"calibration = {priorities['calibration']:.12g}",
            f"latency = {priorities['latency']:.12g}",
            f"model_size = {priorities['model_size']:.12g}",
            "",
            "[evaluation]",
            f"seed = {plan.data.split_seed}",
            f"split_id = {_toml_string(str(next(iter(split_ids))))}",
            "deterministic = true",
            f"train_transforms = {_toml_string_array(train_transforms)}",
            f"eval_transforms = {_toml_string_array(eval_transforms)}",
        ]
    )
    for candidate in candidates:
        lines.extend(
            [
                "",
                "[[candidates]]",
                f"name = {_toml_string(candidate['name'])}",
                f"architecture = {_toml_string(candidate['architecture'])}",
                f"parameters = {candidate['parameters']}",
                f"training_flops = {candidate['training_flops']:.12g}",
                f"latency_ms = {candidate['latency_ms']:.12g}",
                f"accuracy = {candidate['accuracy']:.12g}",
                f"accuracy_std = {candidate['accuracy_std']:.12g}",
                f"corruption_accuracy = {candidate['corruption_accuracy']:.12g}",
                f"ece = {candidate['ece']:.12g}",
                f"seeds = {_toml_int_array(candidate['seeds'])}",
                f"notes = {_toml_string(candidate['notes'])}",
            ]
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output.with_name(f".{output.name}.tmp")
    temporary_output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        generated = load_experiment_config(temporary_output)
        validate_evaluation_policy(generated.evaluation)
    except Exception:
        temporary_output.unlink(missing_ok=True)
        raise
    os.replace(temporary_output, output)
    atomic_write_json(
        output.with_suffix(".summary.json"),
        {
            "experiment": plan.experiment.name,
            "config_fingerprint": plan.fingerprint,
            "git_commit": next(iter(git_commits)),
            "split_id": next(iter(split_ids)),
            "evaluation_contract": contract,
            "corruption_contract": corruption_contract,
            "latency_scope": "post_dataset_tensor_transfer_adapter_and_model_forward",
            "latency_comparable": latency_comparable,
            "software_profile": list(next(iter(software_profiles))),
            "hardware_profiles": [list(item) for item in sorted(hardware, key=str)],
            "ranking_priorities": priorities,
            "candidates": candidates,
        },
    )
    return output
