"""Idealized ReLU activation and gradient variance propagation."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from .schema import ConfigError


@dataclass(frozen=True)
class PropagationTrace:
    fan_in: int
    depth: int
    weight_variance: float
    multiplier: float
    regime: str
    activation_variances: tuple[float, ...]
    gradient_variances: tuple[float, ...]


def he_weight_variance(fan_in: int) -> float:
    if not isinstance(fan_in, int) or isinstance(fan_in, bool) or fan_in <= 0:
        raise ConfigError("fan_in must be a positive integer")
    return 2.0 / fan_in


def relu_variance_multiplier(fan_in: int, weight_variance: float) -> float:
    if not isinstance(fan_in, int) or isinstance(fan_in, bool) or fan_in <= 0:
        raise ConfigError("fan_in must be a positive integer")
    if not isfinite(weight_variance) or weight_variance <= 0:
        raise ConfigError("weight_variance must be a positive finite number")
    return fan_in * weight_variance / 2.0


def variance_for_preset(fan_in: int, preset: str) -> float:
    normalized = preset.strip().lower()
    factors = {"shrinking": 1.0, "he": 2.0, "stable": 2.0, "growing": 4.0}
    if normalized not in factors:
        raise ConfigError("preset must be one of: shrinking, he, stable, growing")
    return factors[normalized] / fan_in


def build_variance_trace(
    *,
    fan_in: int,
    depth: int,
    weight_variance: float,
    initial_activation_variance: float = 1.0,
    output_gradient_variance: float = 1.0,
) -> PropagationTrace:
    if not isinstance(depth, int) or isinstance(depth, bool) or depth < 0:
        raise ConfigError("depth must be a non-negative integer")
    for name, value in (
        ("initial_activation_variance", initial_activation_variance),
        ("output_gradient_variance", output_gradient_variance),
    ):
        if not isfinite(value) or value <= 0:
            raise ConfigError(f"{name} must be a positive finite number")

    multiplier = relu_variance_multiplier(fan_in, weight_variance)
    if multiplier < 0.9:
        regime = "shrinking"
    elif multiplier > 1.1:
        regime = "growing"
    else:
        regime = "approximately stable"

    activations = tuple(initial_activation_variance * multiplier**layer for layer in range(depth + 1))
    gradients_reversed = [output_gradient_variance]
    for _ in range(depth):
        gradients_reversed.append(gradients_reversed[-1] * multiplier)
    gradients = tuple(reversed(gradients_reversed))

    return PropagationTrace(
        fan_in=fan_in,
        depth=depth,
        weight_variance=weight_variance,
        multiplier=multiplier,
        regime=regime,
        activation_variances=activations,
        gradient_variances=gradients,
    )

