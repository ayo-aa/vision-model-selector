"""Concise architecture profiles used to explain, not predetermine, selection."""

from __future__ import annotations

from dataclasses import dataclass

from .schema import Architecture


@dataclass(frozen=True)
class ArchitectureProfile:
    architecture: Architecture
    inductive_bias: str
    core_blocks: tuple[str, ...]
    evidence_to_measure: tuple[str, ...]
    common_risks: tuple[str, ...]
    initialization_note: str


_PROFILES = {
    Architecture.CNN: ArchitectureProfile(
        architecture=Architecture.CNN,
        inductive_bias="Local, translation-shared filters prioritize nearby image structure.",
        core_blocks=("convolution", "nonlinearity", "downsampling", "classifier"),
        evidence_to_measure=("sample efficiency", "corruption robustness", "edge latency"),
        common_risks=("limited global context", "architecture-specific downsampling effects"),
        initialization_note="ReLU convolutional stacks commonly use fan-in-aware He initialization.",
    ),
    Architecture.VIT: ArchitectureProfile(
        architecture=Architecture.VIT,
        inductive_bias="Patch tokens and self-attention can model global interactions directly.",
        core_blocks=("patch embedding", "position encoding", "self-attention", "MLP", "classifier"),
        evidence_to_measure=("data-scale response", "augmentation dependence", "throughput"),
        common_risks=("data hunger", "quadratic token attention cost", "recipe sensitivity"),
        initialization_note="Transformer blocks require attention to residual scaling and normalization as well as weight variance.",
    ),
}


def get_architecture_profile(architecture: Architecture) -> ArchitectureProfile:
    return _PROFILES[architecture]

