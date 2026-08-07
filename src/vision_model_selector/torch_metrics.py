"""Classification metrics used by training and final evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

try:
    import torch
    from torch import Tensor
    from torch.nn import functional as F
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "PyTorch training support is optional. Install with: "
        "python -m pip install -e '.[train]'"
    ) from exc

from .schema import ConfigError


@dataclass(frozen=True)
class ClassificationMetrics:
    examples: int
    loss: float
    top1_accuracy: float
    top5_accuracy: float
    ece: float
    brier_score: float
    worst_class_accuracy: float
    per_class_accuracy: dict[str, float | None]
    coarse_accuracy: float | None = None

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def classification_metrics(
    logits: Tensor,
    targets: Tensor,
    *,
    bins: int = 15,
    coarse_mapping: Sequence[int] | None = None,
) -> ClassificationMetrics:
    """Calculate accuracy, calibration, and class-level reliability metrics."""

    if logits.ndim != 2 or targets.ndim != 1:
        raise ConfigError("logits must be [examples, classes] and targets must be [examples]")
    if logits.shape[0] != targets.shape[0] or logits.shape[0] == 0:
        raise ConfigError("logits and targets must contain the same non-zero number of examples")
    if not isinstance(bins, int) or isinstance(bins, bool) or bins <= 0:
        raise ConfigError("bins must be a positive integer")

    logits = logits.detach().float().cpu()
    targets = targets.detach().long().cpu()
    classes = logits.shape[1]
    if classes <= 0:
        raise ConfigError("logits must contain at least one class")
    if not torch.isfinite(logits).all():
        raise ConfigError("logits must contain only finite values")
    if torch.any((targets < 0) | (targets >= classes)):
        raise ConfigError("targets contain a class outside the logits range")

    probabilities = torch.softmax(logits, dim=1)
    predictions = probabilities.argmax(dim=1)
    confidences = probabilities.max(dim=1).values
    correctness = predictions.eq(targets)
    top_k = min(5, classes)
    top5 = logits.topk(top_k, dim=1).indices.eq(targets[:, None]).any(dim=1)

    ece = torch.tensor(0.0)
    boundaries = torch.linspace(0.0, 1.0, bins + 1)
    for index in range(bins):
        lower = boundaries[index]
        upper = boundaries[index + 1]
        if index == bins - 1:
            members = (confidences >= lower) & (confidences <= upper)
        else:
            members = (confidences >= lower) & (confidences < upper)
        if members.any():
            fraction = members.float().mean()
            bin_accuracy = correctness[members].float().mean()
            bin_confidence = confidences[members].mean()
            ece += fraction * (bin_accuracy - bin_confidence).abs()

    one_hot = F.one_hot(targets, num_classes=classes).float()
    brier = (probabilities - one_hot).square().sum(dim=1).mean()
    per_class: dict[str, float | None] = {}
    for class_index in range(classes):
        members = targets == class_index
        per_class[str(class_index)] = (
            float(correctness[members].float().mean().item()) if members.any() else None
        )

    coarse_accuracy = None
    if coarse_mapping is not None:
        if len(coarse_mapping) != classes:
            raise ConfigError("coarse_mapping must contain one entry per fine class")
        mapping = torch.tensor(tuple(coarse_mapping), dtype=torch.long)
        coarse_accuracy = float(mapping[predictions].eq(mapping[targets]).float().mean().item())

    return ClassificationMetrics(
        examples=targets.numel(),
        loss=float(F.cross_entropy(logits, targets).item()),
        top1_accuracy=float(correctness.float().mean().item()),
        top5_accuracy=float(top5.float().mean().item()),
        ece=float(ece.item()),
        brier_score=float(brier.item()),
        worst_class_accuracy=min(
            value for value in per_class.values() if value is not None
        ),
        per_class_accuracy=per_class,
        coarse_accuracy=coarse_accuracy,
    )
