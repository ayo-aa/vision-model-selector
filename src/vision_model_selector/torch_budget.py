"""Exact parameter and estimated compute preflight for PyTorch models."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any

try:
    import torch
    from torch import Tensor, nn
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "PyTorch training support is optional. Install with: "
        "python -m pip install -e '.[train]'"
    ) from exc

from .torch_models import MultiHeadSelfAttention, count_trainable_parameters


@dataclass(frozen=True)
class ModelBudget:
    parameters: int
    forward_macs: int
    method: str = "module-hooks-v1-plus-explicit-attention"

    @property
    def forward_flops_estimate(self) -> int:
        return 2 * self.forward_macs

    def as_dict(self) -> dict[str, Any]:
        return asdict(self) | {"forward_flops_estimate": self.forward_flops_estimate}


def model_signature(model: nn.Module) -> str:
    payload = [
        (name, list(parameter.shape), str(parameter.dtype))
        for name, parameter in model.state_dict().items()
    ]
    encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def estimate_forward_macs(
    model: nn.Module,
    *,
    channels: int,
    image_size: int,
) -> ModelBudget:
    """Estimate batch-one MACs and document the counting convention.

    Convolution and linear MACs come from output-shape hooks. The QK^T and
    attention-value products are added explicitly because they are raw tensor
    matmuls rather than modules.
    """

    macs = 0
    handles: list[Any] = []

    def conv_hook(module: nn.Conv2d, _inputs: tuple[Tensor, ...], output: Tensor) -> None:
        nonlocal macs
        kernel_height, kernel_width = module.kernel_size
        work_per_output = kernel_height * kernel_width * module.in_channels // module.groups
        macs += output.numel() * work_per_output

    def linear_hook(module: nn.Linear, _inputs: tuple[Tensor, ...], output: Tensor) -> None:
        nonlocal macs
        macs += output.numel() * module.in_features

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            handles.append(module.register_forward_hook(conv_hook))
        elif isinstance(module, nn.Linear):
            handles.append(module.register_forward_hook(linear_hook))

    parameter = next(model.parameters())
    sample = torch.zeros(1, channels, image_size, image_size, device=parameter.device)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            model(sample)
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)

    token_count = None
    if hasattr(model, "patch_size") and hasattr(model, "image_size"):
        patch_size = int(getattr(model, "patch_size"))
        resolved_image_size = int(getattr(model, "image_size"))
        token_count = (resolved_image_size // patch_size) ** 2 + 1
    if token_count is not None:
        for module in model.modules():
            if isinstance(module, MultiHeadSelfAttention):
                macs += 2 * token_count * token_count * module.embed_dim

    return ModelBudget(
        parameters=count_trainable_parameters(model),
        forward_macs=int(macs),
    )


def estimated_training_flops(forward_macs: int, examples_seen: int) -> int:
    """Estimate training FLOPs as 3x forward FLOPs, with 2 FLOPs per MAC."""

    return int(forward_macs * 6 * examples_seen)
