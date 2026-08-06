"""Load experiment manifests from standard-library TOML."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any, Mapping

from .schema import (
    Architecture,
    CandidateMeasurement,
    ConfigError,
    EvaluationPolicy,
    ExperimentConfig,
    Priorities,
    ProjectInfo,
    TaskProfile,
)


def _table(data: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = data.get(name)
    if not isinstance(value, Mapping):
        raise ConfigError(f"missing or invalid [{name}] table")
    return value


def _required(data: Mapping[str, Any], key: str, context: str) -> Any:
    if key not in data:
        raise ConfigError(f"missing required field {context}.{key}")
    return data[key]


def experiment_config_from_mapping(data: Mapping[str, Any]) -> ExperimentConfig:
    project_data = _table(data, "project")
    task_data = _table(data, "task")
    priority_data = _table(data, "priorities")
    evaluation_data = _table(data, "evaluation")

    raw_candidates = data.get("candidates")
    if not isinstance(raw_candidates, list):
        raise ConfigError("[[candidates]] entries are required")

    project = ProjectInfo(
        name=str(_required(project_data, "name", "project")),
        parameter_tolerance=float(project_data.get("parameter_tolerance", 0.05)),
        training_flops_tolerance=float(project_data.get("training_flops_tolerance", 0.10)),
        architecture_prior_strength=float(project_data.get("architecture_prior_strength", 0.02)),
    )
    task = TaskProfile(
        training_examples=int(_required(task_data, "training_examples", "task")),
        classes=int(_required(task_data, "classes", "task")),
        image_height=int(_required(task_data, "image_height", "task")),
        image_width=int(_required(task_data, "image_width", "task")),
        channels=int(_required(task_data, "channels", "task")),
        max_parameters=(int(task_data["max_parameters"]) if "max_parameters" in task_data else None),
        max_training_flops=(
            float(task_data["max_training_flops"]) if "max_training_flops" in task_data else None
        ),
        max_latency_ms=float(task_data["max_latency_ms"]) if "max_latency_ms" in task_data else None,
        augmentation_strength=float(task_data.get("augmentation_strength", 0.5)),
    )
    priorities = Priorities(
        quality=float(_required(priority_data, "quality", "priorities")),
        robustness=float(_required(priority_data, "robustness", "priorities")),
        calibration=float(_required(priority_data, "calibration", "priorities")),
        latency=float(_required(priority_data, "latency", "priorities")),
        model_size=float(_required(priority_data, "model_size", "priorities")),
    )
    evaluation = EvaluationPolicy(
        seed=int(_required(evaluation_data, "seed", "evaluation")),
        split_id=str(_required(evaluation_data, "split_id", "evaluation")),
        deterministic=bool(_required(evaluation_data, "deterministic", "evaluation")),
        train_transforms=tuple(evaluation_data.get("train_transforms", ())),
        eval_transforms=tuple(evaluation_data.get("eval_transforms", ())),
    )

    candidates: list[CandidateMeasurement] = []
    for index, item in enumerate(raw_candidates):
        if not isinstance(item, Mapping):
            raise ConfigError(f"candidates[{index}] must be a table")
        context = f"candidates[{index}]"
        raw_seeds = _required(item, "seeds", context)
        if not isinstance(raw_seeds, list):
            raise ConfigError(f"{context}.seeds must be an array")
        candidates.append(
            CandidateMeasurement(
                name=str(_required(item, "name", context)),
                architecture=Architecture.parse(str(_required(item, "architecture", context))),
                parameters=int(_required(item, "parameters", context)),
                training_flops=float(_required(item, "training_flops", context)),
                latency_ms=float(_required(item, "latency_ms", context)),
                accuracy=float(_required(item, "accuracy", context)),
                accuracy_std=float(_required(item, "accuracy_std", context)),
                corruption_accuracy=float(_required(item, "corruption_accuracy", context)),
                ece=float(_required(item, "ece", context)),
                seeds=tuple(int(seed) for seed in raw_seeds),
                notes=str(item.get("notes", "")),
            )
        )

    return ExperimentConfig(
        project=project,
        task=task,
        priorities=priorities,
        evaluation=evaluation,
        candidates=tuple(candidates),
    )


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    config_path = Path(path)
    try:
        with config_path.open("rb") as handle:
            data = tomllib.load(handle)
    except FileNotFoundError as exc:
        raise ConfigError(f"configuration file not found: {config_path}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid TOML in {config_path}: {exc}") from exc
    return experiment_config_from_mapping(data)

