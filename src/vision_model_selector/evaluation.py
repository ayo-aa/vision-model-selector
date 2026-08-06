"""Deterministic evaluation checks and small metric helpers."""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
from math import sqrt
from typing import Iterable, Sequence

from .schema import ConfigError, EvaluationPolicy


_STOCHASTIC_EXACT = {
    "auto_augment",
    "autoaugment",
    "color_jitter",
    "colorjitter",
    "cut_mix",
    "cutmix",
    "mix_up",
    "mixup",
    "rand_augment",
    "randaugment",
    "random_crop",
    "random_erasing",
    "random_horizontal_flip",
    "random_resized_crop",
    "random_rotation",
    "random_vertical_flip",
    "trivial_augment",
    "trivialaugment",
}


def normalize_transform_name(name: str) -> str:
    normalized = re.sub(r"(?<!^)(?=[A-Z])", "_", name.strip()).lower()
    normalized = re.sub(r"[^a-z0-9]+", "_", normalized).strip("_")
    return normalized


def stochastic_eval_transforms(transforms: Iterable[str]) -> tuple[str, ...]:
    unsafe: list[str] = []
    for original in transforms:
        normalized = normalize_transform_name(original)
        if "random" in normalized or normalized in _STOCHASTIC_EXACT:
            unsafe.append(original)
            continue
        if any(
            token in normalized
            for token in ("color_jitter", "mix_up", "mixup", "cut_mix", "cutmix", "rand_augment", "randaugment")
        ):
            unsafe.append(original)
    return tuple(unsafe)


def validate_evaluation_policy(policy: EvaluationPolicy) -> None:
    if not policy.deterministic:
        raise ConfigError("evaluation.deterministic must be true for comparable validation/test results")
    unsafe = stochastic_eval_transforms(policy.eval_transforms)
    if unsafe:
        joined = ", ".join(unsafe)
        raise ConfigError(
            "stochastic transforms are not allowed in evaluation: "
            f"{joined}. Keep them in evaluation.train_transforms only."
        )


def evaluation_fingerprint(policy: EvaluationPolicy) -> str:
    validate_evaluation_policy(policy)
    payload = {
        "seed": policy.seed,
        "split_id": policy.split_id,
        "deterministic": policy.deterministic,
        "eval_transforms": [normalize_transform_name(item) for item in policy.eval_transforms],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def set_reproducibility(seed: int) -> dict[str, str | int | bool]:
    """Seed available runtimes and return a manifest of applied settings.

    NumPy and PyTorch are optional. Their settings are applied only when already
    installed; the core package does not depend on either library.
    """

    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ConfigError("seed must be a non-negative integer")

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    manifest: dict[str, str | int | bool] = {
        "seed": seed,
        "python_random": True,
        "numpy": False,
        "torch": False,
        "torch_deterministic_algorithms": False,
    }

    try:
        import numpy as np  # type: ignore
    except ImportError:
        pass
    else:
        np.random.seed(seed)
        manifest["numpy"] = True

    try:
        import torch  # type: ignore
    except ImportError:
        pass
    else:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
        manifest["torch"] = True
        manifest["torch_deterministic_algorithms"] = True

    return manifest


def mean_and_sample_std(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        raise ConfigError("at least one value is required")
    if any(not 0.0 <= value <= 1.0 for value in values):
        raise ConfigError("metric values must be between 0 and 1")
    mean = sum(values) / len(values)
    if len(values) == 1:
        return mean, 0.0
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return mean, sqrt(variance)


def expected_calibration_error(
    confidences: Sequence[float], correctness: Sequence[bool], bins: int = 15
) -> float:
    if len(confidences) != len(correctness) or not confidences:
        raise ConfigError("confidences and correctness must have the same non-zero length")
    if bins <= 0:
        raise ConfigError("bins must be positive")
    if any(not 0.0 <= confidence <= 1.0 for confidence in confidences):
        raise ConfigError("confidences must be between 0 and 1")

    total = len(confidences)
    error = 0.0
    for bin_index in range(bins):
        lower = bin_index / bins
        upper = (bin_index + 1) / bins
        indices = [
            index
            for index, confidence in enumerate(confidences)
            if lower <= confidence < upper or (bin_index == bins - 1 and confidence == 1.0)
        ]
        if not indices:
            continue
        mean_confidence = sum(confidences[index] for index in indices) / len(indices)
        mean_accuracy = sum(bool(correctness[index]) for index in indices) / len(indices)
        error += len(indices) / total * abs(mean_accuracy - mean_confidence)
    return error
