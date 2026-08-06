"""Typed configuration objects and validation rules."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from math import isfinite
from typing import Iterable


class ConfigError(ValueError):
    """Raised when an experiment manifest is unsafe or internally inconsistent."""


class Architecture(str, Enum):
    CNN = "cnn"
    VIT = "vit"

    @classmethod
    def parse(cls, value: str) -> "Architecture":
        try:
            return cls(value.strip().lower())
        except (AttributeError, ValueError) as exc:
            allowed = ", ".join(item.value for item in cls)
            raise ConfigError(f"architecture must be one of: {allowed}") from exc


def _require_positive(name: str, value: float) -> None:
    if not isfinite(value) or value <= 0:
        raise ConfigError(f"{name} must be a positive finite number")


def _require_probability(name: str, value: float) -> None:
    if not isfinite(value) or not 0.0 <= value <= 1.0:
        raise ConfigError(f"{name} must be between 0 and 1")


def _clean_transforms(values: Iterable[str], field_name: str) -> tuple[str, ...]:
    result = tuple(str(value).strip() for value in values)
    if any(not value for value in result):
        raise ConfigError(f"{field_name} cannot contain empty transform names")
    return result


@dataclass(frozen=True)
class ProjectInfo:
    name: str
    parameter_tolerance: float = 0.05
    training_flops_tolerance: float = 0.10
    architecture_prior_strength: float = 0.02

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ConfigError("project.name cannot be empty")
        for field_name in ("parameter_tolerance", "training_flops_tolerance"):
            value = getattr(self, field_name)
            if not 0.0 <= value <= 1.0:
                raise ConfigError(f"project.{field_name} must be between 0 and 1")
        if not 0.0 <= self.architecture_prior_strength <= 0.05:
            raise ConfigError("project.architecture_prior_strength must be between 0 and 0.05")


@dataclass(frozen=True)
class TaskProfile:
    training_examples: int
    classes: int
    image_height: int
    image_width: int
    channels: int
    max_parameters: int | None = None
    max_training_flops: float | None = None
    max_latency_ms: float | None = None
    augmentation_strength: float = 0.5

    def __post_init__(self) -> None:
        for name in ("training_examples", "classes", "image_height", "image_width", "channels"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ConfigError(f"task.{name} must be a positive integer")
        if self.max_parameters is not None:
            _require_positive("task.max_parameters", float(self.max_parameters))
        if self.max_training_flops is not None:
            _require_positive("task.max_training_flops", self.max_training_flops)
        if self.max_latency_ms is not None:
            _require_positive("task.max_latency_ms", self.max_latency_ms)
        _require_probability("task.augmentation_strength", self.augmentation_strength)

    @property
    def examples_per_class(self) -> float:
        return self.training_examples / self.classes


@dataclass(frozen=True)
class Priorities:
    quality: float
    robustness: float
    calibration: float
    latency: float
    model_size: float

    def __post_init__(self) -> None:
        values = self.as_dict()
        for name, value in values.items():
            _require_probability(f"priorities.{name}", value)
        total = sum(values.values())
        if abs(total - 1.0) > 1e-6:
            raise ConfigError(f"priority weights must sum to 1.0; got {total:.6f}")

    def as_dict(self) -> dict[str, float]:
        return {
            "quality": self.quality,
            "robustness": self.robustness,
            "calibration": self.calibration,
            "latency": self.latency,
            "model_size": self.model_size,
        }


@dataclass(frozen=True)
class EvaluationPolicy:
    seed: int
    split_id: str
    deterministic: bool
    train_transforms: tuple[str, ...] = field(default_factory=tuple)
    eval_transforms: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not isinstance(self.seed, int) or isinstance(self.seed, bool) or self.seed < 0:
            raise ConfigError("evaluation.seed must be a non-negative integer")
        if not self.split_id.strip():
            raise ConfigError("evaluation.split_id cannot be empty")
        object.__setattr__(
            self,
            "train_transforms",
            _clean_transforms(self.train_transforms, "evaluation.train_transforms"),
        )
        object.__setattr__(
            self,
            "eval_transforms",
            _clean_transforms(self.eval_transforms, "evaluation.eval_transforms"),
        )


@dataclass(frozen=True)
class CandidateMeasurement:
    name: str
    architecture: Architecture
    parameters: int
    training_flops: float
    latency_ms: float
    accuracy: float
    accuracy_std: float
    corruption_accuracy: float
    ece: float
    seeds: tuple[int, ...]
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ConfigError("candidate.name cannot be empty")
        if not isinstance(self.architecture, Architecture):
            raise ConfigError("candidate.architecture must be an Architecture")
        if not isinstance(self.parameters, int) or isinstance(self.parameters, bool):
            raise ConfigError("candidate.parameters must be an integer")
        _require_positive("candidate.parameters", float(self.parameters))
        _require_positive("candidate.training_flops", self.training_flops)
        _require_positive("candidate.latency_ms", self.latency_ms)
        _require_probability("candidate.accuracy", self.accuracy)
        _require_probability("candidate.corruption_accuracy", self.corruption_accuracy)
        _require_probability("candidate.ece", self.ece)
        if not isfinite(self.accuracy_std) or self.accuracy_std < 0:
            raise ConfigError("candidate.accuracy_std must be a non-negative finite number")
        if not self.seeds:
            raise ConfigError("candidate.seeds must contain at least one seed")
        if any(not isinstance(seed, int) or isinstance(seed, bool) or seed < 0 for seed in self.seeds):
            raise ConfigError("candidate.seeds must contain non-negative integers")
        if len(set(self.seeds)) != len(self.seeds):
            raise ConfigError("candidate.seeds cannot contain duplicates")


@dataclass(frozen=True)
class ExperimentConfig:
    project: ProjectInfo
    task: TaskProfile
    priorities: Priorities
    evaluation: EvaluationPolicy
    candidates: tuple[CandidateMeasurement, ...]

    def __post_init__(self) -> None:
        if len(self.candidates) < 2:
            raise ConfigError("at least two candidate measurements are required")
        names = [candidate.name for candidate in self.candidates]
        if len(set(names)) != len(names):
            raise ConfigError("candidate names must be unique")

