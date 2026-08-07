"""Small, independently implemented PyTorch CNN and ViT reference models."""

from __future__ import annotations

import math
from typing import Any

try:
    import torch
    from torch import Tensor, nn
except ImportError as exc:  # pragma: no cover - exercised by the core-only install
    raise ImportError(
        "PyTorch training support is optional. Install with: "
        "python -m pip install -e '.[ml]'"
    ) from exc

from .schema import Architecture, ConfigError
from .training_config import ModelTrainingPlan


class ResidualBlock(nn.Module):
    """Two-convolution residual block for small images."""

    expansion = 1

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        if in_channels <= 0 or out_channels <= 0:
            raise ConfigError("residual block channels must be positive")
        if stride not in {1, 2}:
            raise ConfigError("residual block stride must be 1 or 2")
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()
        self.activation = nn.ReLU(inplace=True)

    def forward(self, inputs: Tensor) -> Tensor:
        residual = self.shortcut(inputs)
        hidden = self.activation(self.bn1(self.conv1(inputs)))
        hidden = self.bn2(self.conv2(hidden))
        return self.activation(hidden + residual)


class ResidualCNN(nn.Module):
    """Configurable residual CNN with global average pooling."""

    def __init__(
        self,
        *,
        channels: int,
        classes: int,
        widths: tuple[int, ...],
        blocks: tuple[int, ...],
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if channels <= 0 or classes <= 0:
            raise ConfigError("CNN channels and classes must be positive")
        if not widths or len(widths) != len(blocks):
            raise ConfigError("CNN widths and blocks must have equal non-zero lengths")
        if any(width <= 0 for width in widths):
            raise ConfigError("CNN widths must be positive")
        if any(block_count <= 0 for block_count in blocks):
            raise ConfigError("CNN block counts must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ConfigError("CNN dropout must be between 0 (inclusive) and 1 (exclusive)")
        self.stem = nn.Sequential(
            nn.Conv2d(channels, widths[0], kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(widths[0]),
            nn.ReLU(inplace=True),
        )
        stages: list[nn.Module] = []
        in_channels = widths[0]
        for stage_index, (out_channels, block_count) in enumerate(zip(widths, blocks, strict=True)):
            for block_index in range(block_count):
                stride = 2 if stage_index > 0 and block_index == 0 else 1
                stages.append(ResidualBlock(in_channels, out_channels, stride=stride))
                in_channels = out_channels
        self.stages = nn.Sequential(*stages)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(widths[-1], classes)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.01)
            nn.init.zeros_(module.bias)

    def forward(self, inputs: Tensor) -> Tensor:
        hidden = self.stages(self.stem(inputs))
        # An explicit spatial mean is deterministic on CUDA. PyTorch documents
        # AdaptiveAvgPool2d backward as nondeterministic on CUDA.
        pooled = hidden.mean(dim=(-2, -1))
        return self.classifier(self.dropout(pooled))


class MultiHeadSelfAttention(nn.Module):
    """Explicit scaled dot-product multi-head self-attention.

    Attention probabilities are optionally returned before dropout so callers can
    inspect a normalized distribution rather than a stochastically masked tensor.
    """

    def __init__(self, *, embed_dim: int, heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if embed_dim <= 0 or heads <= 0:
            raise ConfigError("attention embed_dim and heads must be positive")
        if embed_dim % heads:
            raise ConfigError("attention embed_dim must be divisible by heads")
        if not 0.0 <= dropout < 1.0:
            raise ConfigError("attention dropout must be between 0 (inclusive) and 1 (exclusive)")

        self.embed_dim = embed_dim
        self.heads = heads
        self.head_dim = embed_dim // heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

    def forward(
        self,
        inputs: Tensor,
        *,
        return_attention: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        if inputs.ndim != 3:
            raise ValueError("attention input must have shape [batch, tokens, embedding]")
        if inputs.shape[-1] != self.embed_dim:
            raise ValueError(
                f"attention expected embedding dimension {self.embed_dim}; "
                f"received {inputs.shape[-1]}"
            )

        batch_size, token_count, _ = inputs.shape
        query_key_value = self.qkv(inputs)
        query_key_value = query_key_value.reshape(
            batch_size,
            token_count,
            3,
            self.heads,
            self.head_dim,
        )
        query_key_value = query_key_value.permute(2, 0, 3, 1, 4)
        query, key, value = query_key_value.unbind(dim=0)

        scores = torch.matmul(query, key.transpose(-2, -1)) * self.scale
        probabilities = torch.softmax(scores, dim=-1)
        attended = torch.matmul(self.attn_drop(probabilities), value)
        attended = attended.transpose(1, 2).reshape(batch_size, token_count, self.embed_dim)
        output = self.proj_drop(self.proj(attended))
        if return_attention:
            return output, probabilities
        return output


class TransformerMLP(nn.Module):
    """Two-layer GELU feed-forward network used inside a transformer block."""

    def __init__(self, *, embed_dim: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        if embed_dim <= 0 or hidden_dim <= 0:
            raise ConfigError("transformer MLP dimensions must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ConfigError("MLP dropout must be between 0 (inclusive) and 1 (exclusive)")
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, embed_dim)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, inputs: Tensor) -> Tensor:
        hidden = self.drop1(self.act(self.fc1(inputs)))
        return self.drop2(self.fc2(hidden))


class PreNormTransformerBlock(nn.Module):
    """Pre-normalized attention and MLP residual block."""

    def __init__(
        self,
        *,
        embed_dim: int,
        heads: int,
        mlp_ratio: float,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if mlp_ratio <= 0:
            raise ConfigError("transformer mlp_ratio must be positive")
        hidden_dim = int(embed_dim * mlp_ratio)
        if hidden_dim <= 0:
            raise ConfigError("transformer mlp_ratio produces an empty hidden layer")
        # ViT/DeiT reference implementations use epsilon 1e-6.
        self.norm1 = nn.LayerNorm(embed_dim, eps=1e-6)
        self.attn = MultiHeadSelfAttention(
            embed_dim=embed_dim,
            heads=heads,
            dropout=dropout,
        )
        self.norm2 = nn.LayerNorm(embed_dim, eps=1e-6)
        self.mlp = TransformerMLP(
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

    def forward(
        self,
        inputs: Tensor,
        *,
        return_attention: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        normalized = self.norm1(inputs)
        if return_attention:
            attention_output, probabilities = self.attn(
                normalized,
                return_attention=True,
            )
            hidden = inputs + attention_output
            output = hidden + self.mlp(self.norm2(hidden))
            return output, probabilities

        attention_output = self.attn(normalized)
        hidden = inputs + attention_output
        return hidden + self.mlp(self.norm2(hidden))


class CompactVisionTransformer(nn.Module):
    """Pre-normalized Vision Transformer for fixed-size small images."""

    def __init__(
        self,
        *,
        channels: int,
        classes: int,
        image_size: int,
        patch_size: int,
        embed_dim: int,
        depth: int,
        heads: int,
        mlp_ratio: float,
        dropout: float,
    ) -> None:
        super().__init__()
        if channels <= 0 or classes <= 0:
            raise ConfigError("ViT channels and classes must be positive")
        if image_size <= 0 or patch_size <= 0:
            raise ConfigError("ViT image_size and patch_size must be positive")
        if image_size % patch_size:
            raise ConfigError("image_size must be divisible by patch_size")
        if embed_dim <= 0 or depth <= 0 or heads <= 0:
            raise ConfigError("ViT embed_dim, depth, and heads must be positive")
        if embed_dim % heads:
            raise ConfigError("embed_dim must be divisible by heads")
        if mlp_ratio <= 0:
            raise ConfigError("ViT mlp_ratio must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ConfigError("ViT dropout must be between 0 (inclusive) and 1 (exclusive)")
        self.channels = channels
        self.image_size = image_size
        self.patch_size = patch_size
        self.patch_embedding = nn.Conv2d(
            channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )
        patch_count = (image_size // patch_size) ** 2
        self.class_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.position_embedding = nn.Parameter(torch.zeros(1, patch_count + 1, embed_dim))
        self.embedding_dropout = nn.Dropout(dropout)
        self.encoder = nn.ModuleList(
            PreNormTransformerBlock(
                embed_dim=embed_dim,
                heads=heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
            )
            for _ in range(depth)
        )
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.classifier = nn.Linear(embed_dim, classes)
        self.apply(self._initialize)
        nn.init.trunc_normal_(self.class_token, std=0.02)
        nn.init.trunc_normal_(self.position_embedding, std=0.02)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Conv2d):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward_features(self, inputs: Tensor) -> Tensor:
        """Return normalized CLS-token features before the classification head."""

        if inputs.ndim != 4:
            raise ValueError("ViT input must have shape [batch, channels, height, width]")
        if inputs.shape[1] != self.channels:
            raise ValueError(
                f"ViT expected {self.channels} input channels; received {inputs.shape[1]}"
            )
        if tuple(inputs.shape[-2:]) != (self.image_size, self.image_size):
            raise ValueError(
                f"ViT expected {self.image_size}x{self.image_size} inputs; "
                f"received {inputs.shape[-2]}x{inputs.shape[-1]}"
            )
        patches = self.patch_embedding(inputs).flatten(2).transpose(1, 2)
        class_tokens = self.class_token.expand(inputs.shape[0], -1, -1)
        hidden = torch.cat((class_tokens, patches), dim=1)
        hidden = self.embedding_dropout(hidden + self.position_embedding)
        for block in self.encoder:
            hidden = block(hidden)
        hidden = self.norm(hidden)
        return hidden[:, 0]

    def forward(self, inputs: Tensor) -> Tensor:
        return self.classifier(self.forward_features(inputs))


def build_torch_model(
    plan: ModelTrainingPlan,
    *,
    channels: int,
    classes: int,
    image_size: int,
) -> nn.Module:
    if plan.architecture is Architecture.CNN:
        return ResidualCNN(
            channels=channels,
            classes=classes,
            widths=plan.widths,
            blocks=plan.blocks,
            dropout=plan.dropout,
        )
    if plan.architecture is Architecture.VIT:
        return CompactVisionTransformer(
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
    raise ConfigError(f"unsupported architecture: {plan.architecture}")


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def model_summary(model: nn.Module, plan: ModelTrainingPlan) -> dict[str, Any]:
    return {
        "name": plan.name,
        "architecture": plan.architecture.value,
        "trainable_parameters": count_trainable_parameters(model),
    }
