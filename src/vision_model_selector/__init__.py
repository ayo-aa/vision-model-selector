"""Auditable selection utilities for matched-budget vision experiments."""

from .config import load_experiment_config
from .evaluation import evaluation_fingerprint, validate_evaluation_policy
from .initialization import PropagationTrace, build_variance_trace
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
from .selector import SelectionReport, select_model

__all__ = [
    "Architecture",
    "CandidateMeasurement",
    "ConfigError",
    "EvaluationPolicy",
    "ExperimentConfig",
    "Priorities",
    "ProjectInfo",
    "PropagationTrace",
    "SelectionReport",
    "TaskProfile",
    "build_variance_trace",
    "evaluation_fingerprint",
    "load_experiment_config",
    "select_model",
    "validate_evaluation_policy",
]

__version__ = "0.1.0"

