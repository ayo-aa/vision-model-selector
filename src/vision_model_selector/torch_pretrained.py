"""Pretrained transfer models and custom DeiT checkpoint compatibility."""

from __future__ import annotations

import hashlib
import importlib.metadata
from dataclasses import dataclass
from typing import Any

try:
    import torch
    from torch import Tensor, nn
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "PyTorch training support is optional. Install with: "
        "python -m pip install -e '.[train]'"
    ) from exc

from .schema import Architecture, ConfigError
from .torch_models import CompactVisionTransformer
from .training_config import ModelTrainingPlan


_KNOWN_PROVENANCE = {
    "resnet10t.c3_in1k": {
        "source": "https://huggingface.co/timm/resnet10t.c3_in1k",
        "license": "Apache-2.0",
        "pretraining_dataset": "ImageNet-1K",
    },
    "deit_tiny_patch16_224.fb_in1k": {
        "source": "https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k",
        "license": "Apache-2.0",
        "pretraining_dataset": "ImageNet-1K",
    },
}

_EXPECTED_STATE_SHA256 = {
    "resnet10t.c3_in1k": (
        "d7f0448bd1f65969e0c8c490dfc444101524e0c30469a4b156534ed77d75e739"
    ),
    "deit_tiny_patch16_224.fb_in1k": (
        "2f4ccb35d484075cf3e1197bcf34e4966998552c260e153c94bbd321c7ee3e6f"
    ),
}


@dataclass(frozen=True)
class PretrainedModelBundle:
    model: nn.Module
    provenance: dict[str, Any]


class DeterministicGlobalAveragePool(nn.Module):
    """Spatial mean replacement for CUDA-nondeterministic adaptive pooling."""

    def forward(self, inputs: Tensor) -> Tensor:
        if inputs.ndim != 4:
            raise ValueError("global average pooling expects [batch, channels, height, width]")
        return inputs.mean(dim=(-2, -1))


def _state_dict_digest(state_dict: dict[str, Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state_dict):
        tensor = state_dict[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _custom_deit_from_timm(
    source: nn.Module,
    plan: ModelTrainingPlan,
    *,
    channels: int,
    classes: int,
) -> tuple[CompactVisionTransformer, dict[str, Any]]:
    image_size = plan.input_size or 224
    model = CompactVisionTransformer(
        channels=channels,
        classes=classes,
        image_size=image_size,
        patch_size=plan.patch_size,
        embed_dim=plan.embed_dim,
        depth=plan.depth,
        heads=plan.heads,
        mlp_ratio=plan.mlp_ratio,
        dropout=plan.dropout,
    )
    source_state = source.state_dict()
    mapped: dict[str, Tensor] = {}
    for source_name, value in source_state.items():
        if source_name.startswith("head."):
            continue
        destination_name = source_name
        destination_name = destination_name.replace("patch_embed.proj.", "patch_embedding.")
        destination_name = destination_name.replace("cls_token", "class_token")
        destination_name = destination_name.replace("pos_embed", "position_embedding")
        destination_name = destination_name.replace("blocks.", "encoder.")
        if destination_name in model.state_dict():
            mapped[destination_name] = value

    incompatible = model.load_state_dict(mapped, strict=False)
    expected_missing = {"classifier.weight", "classifier.bias"}
    missing = set(incompatible.missing_keys)
    unexpected = set(incompatible.unexpected_keys)
    if missing != expected_missing or unexpected:
        raise ConfigError(
            "pretrained DeiT mapping was incomplete: "
            f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
        )

    source.eval()
    model.eval()
    fixed = torch.linspace(
        -1.0,
        1.0,
        steps=channels * image_size * image_size,
        dtype=torch.float32,
    ).reshape(1, channels, image_size, image_size)
    with torch.no_grad():
        source_tokens = source.forward_features(fixed)
        if hasattr(source, "forward_head"):
            source_features = source.forward_head(source_tokens, pre_logits=True)
        elif source_tokens.ndim == 3:
            source_features = source_tokens[:, 0]
        else:
            source_features = source_tokens
        custom_features = model.forward_features(fixed)
    maximum_error = float((source_features - custom_features).abs().max().item())
    if maximum_error > 1e-5:
        raise ConfigError(
            "custom DeiT does not reproduce the source checkpoint; "
            f"maximum feature error was {maximum_error:.3g}"
        )
    coverage = len(mapped) / max(len(model.state_dict()) - len(expected_missing), 1)
    return model, {
        "custom_checkpoint_mapping": True,
        "mapped_tensor_count": len(mapped),
        "mapping_coverage": coverage,
        "feature_parity_max_abs_error": maximum_error,
        "source_state_sha256": _state_dict_digest(source_state),
        "missing_keys": sorted(missing),
        "unexpected_keys": sorted(unexpected),
    }


def build_transfer_architecture_for_budget(
    plan: ModelTrainingPlan,
    *,
    channels: int,
    classes: int,
) -> nn.Module:
    """Build the exact transfer architecture without downloading public weights."""

    if plan.provider != "timm" or plan.model_id is None:
        raise ConfigError("transfer architecture inspection requires provider=timm and model_id")
    try:
        import timm
    except ImportError as exc:
        raise ImportError(
            "The pretrained transfer arm requires timm. Install with: "
            "python -m pip install -e '.[train]'"
        ) from exc

    source = timm.create_model(plan.model_id, pretrained=False)
    if plan.architecture is Architecture.VIT and plan.model_id.startswith("deit_tiny"):
        model, _mapping = _custom_deit_from_timm(
            source,
            plan,
            channels=channels,
            classes=classes,
        )
        return model
    source.reset_classifier(classes)
    if not hasattr(source, "global_pool"):
        raise ConfigError("supported ResNet source does not expose global_pool")
    source.global_pool = DeterministicGlobalAveragePool()
    return source


def build_pretrained_model(
    plan: ModelTrainingPlan,
    *,
    channels: int,
    classes: int,
) -> PretrainedModelBundle:
    if plan.provider != "timm" or not plan.pretrained or plan.model_id is None:
        raise ConfigError("pretrained M2 models currently require provider=timm and model_id")
    try:
        import timm
    except ImportError as exc:
        raise ImportError(
            "The pretrained transfer arm requires timm. Install with: "
            "python -m pip install -e '.[train]'"
        ) from exc

    source = timm.create_model(plan.model_id, pretrained=True)
    source_state_sha256 = _state_dict_digest(source.state_dict())
    expected_state_sha256 = _EXPECTED_STATE_SHA256.get(plan.model_id)
    if expected_state_sha256 is None or source_state_sha256 != expected_state_sha256:
        raise ConfigError(
            "downloaded pretrained state does not match the repository's reviewed "
            f"digest for {plan.model_id}: {source_state_sha256}"
        )
    mapping: dict[str, Any] = {"custom_checkpoint_mapping": False}
    if plan.architecture is Architecture.VIT and plan.model_id.startswith("deit_tiny"):
        model, mapping = _custom_deit_from_timm(
            source,
            plan,
            channels=channels,
            classes=classes,
        )
        implementation = "vision_model_selector.CompactVisionTransformer"
    else:
        source.reset_classifier(classes)
        if not hasattr(source, "global_pool"):
            raise ConfigError("supported ResNet source does not expose global_pool")
        source.global_pool = DeterministicGlobalAveragePool()
        model = source
        implementation = f"timm:{plan.model_id}"
        mapping["source_state_sha256"] = source_state_sha256

    known = _KNOWN_PROVENANCE.get(plan.model_id, {})
    provenance = {
        "provider": "timm",
        "provider_version": importlib.metadata.version("timm"),
        "model_id": plan.model_id,
        "weights": "model-card-default",
        "pretrained": True,
        "implementation": implementation,
        **known,
        **mapping,
    }
    return PretrainedModelBundle(model=model, provenance=provenance)


def classifier_module(model: nn.Module) -> nn.Module:
    if hasattr(model, "classifier") and isinstance(model.classifier, nn.Module):
        return model.classifier
    if hasattr(model, "get_classifier"):
        classifier = model.get_classifier()
        if isinstance(classifier, nn.Module):
            return classifier
    if hasattr(model, "head") and isinstance(model.head, nn.Module):
        return model.head
    raise ConfigError("could not identify the pretrained model classifier")


def set_backbone_trainable(model: nn.Module, *, trainable: bool) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = trainable
    for parameter in classifier_module(model).parameters():
        parameter.requires_grad = True
