"""Configuration for reproducible CNN-versus-ViT training experiments."""

from __future__ import annotations

import hashlib
import json
import math
import re
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

from .schema import Architecture, ConfigError, Priorities


_PRETRAINED_IDENTITY_FIELDS = (
    "provider",
    "provider_version",
    "model_id",
    "weights",
    "pretrained",
    "implementation",
    "source_state_sha256",
    "custom_checkpoint_mapping",
    "source",
    "license",
    "pretraining_dataset",
)


def pretrained_identity(provenance: Mapping[str, Any]) -> dict[str, Any]:
    """Select stable fields that identify model code and loaded source weights."""

    return {
        field: provenance[field]
        for field in _PRETRAINED_IDENTITY_FIELDS
        if field in provenance
    }


def _positive_int(name: str, value: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ConfigError(f"{name} must be a positive integer")
    return value


def _positive_float(name: str, value: float) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ConfigError(f"{name} must be a positive finite number")
    if not math.isfinite(float(value)) or value <= 0:
        raise ConfigError(f"{name} must be a positive finite number")
    return value


def _optional_positive_int(name: str, value: int | None) -> int | None:
    return None if value is None else _positive_int(name, value)


def _safe_path_segment(name: str, value: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value):
        raise ConfigError(
            f"{name} must be a portable path-safe name using letters, numbers, '.', '_', or '-'"
        )


@dataclass(frozen=True)
class TrainingProject:
    name: str
    seeds: tuple[int, ...]
    device: str = "auto"
    deterministic: bool = True

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ConfigError("experiment.name cannot be empty")
        _safe_path_segment("experiment.name", self.name)
        if not self.seeds:
            raise ConfigError("experiment.seeds must contain at least one seed")
        if any(
            not isinstance(seed, int) or isinstance(seed, bool) or seed < 0
            for seed in self.seeds
        ):
            raise ConfigError("experiment.seeds must contain non-negative integers")
        if len(set(self.seeds)) != len(self.seeds):
            raise ConfigError("experiment.seeds cannot contain duplicates")
        if self.device not in {"auto", "cpu", "cuda", "mps"}:
            raise ConfigError("experiment.device must be auto, cpu, cuda, or mps")
        if not self.deterministic:
            raise ConfigError("experiment.deterministic must be true for comparable runs")


@dataclass(frozen=True)
class DatasetPlan:
    name: str
    root: str
    classes: int
    image_size: int
    channels: int
    train_samples: int
    validation_samples: int
    test_samples: int
    num_workers: int = 0
    download: bool = False
    corruption_severity: float = 0.15
    split_seed: int = 4771
    data_fraction: float = 1.0

    def __post_init__(self) -> None:
        if self.name not in {"synthetic", "cifar100"}:
            raise ConfigError("data.name must be synthetic or cifar100")
        if not self.root.strip():
            raise ConfigError("data.root cannot be empty")
        for field_name in (
            "classes",
            "image_size",
            "channels",
            "train_samples",
            "validation_samples",
            "test_samples",
        ):
            _positive_int(f"data.{field_name}", getattr(self, field_name))
        if self.num_workers < 0:
            raise ConfigError("data.num_workers must be non-negative")
        if (
            not isinstance(self.split_seed, int)
            or isinstance(self.split_seed, bool)
            or self.split_seed < 0
        ):
            raise ConfigError("data.split_seed must be a non-negative integer")
        if not 0.0 <= self.corruption_severity <= 1.0:
            raise ConfigError("data.corruption_severity must be between 0 and 1")
        if not isinstance(self.data_fraction, (int, float)) or isinstance(
            self.data_fraction, bool
        ):
            raise ConfigError("data.data_fraction must be greater than 0 and at most 1")
        if not math.isfinite(float(self.data_fraction)) or not 0.0 < self.data_fraction <= 1.0:
            raise ConfigError("data.data_fraction must be greater than 0 and at most 1")
        if self.name == "cifar100" and (
            self.classes,
            self.image_size,
            self.channels,
        ) != (100, 32, 3):
            raise ConfigError(
                "cifar100 requires classes=100, image_size=32, and channels=3"
            )
        if self.name == "cifar100" and (
            self.train_samples + self.validation_samples > 50_000
        ):
            raise ConfigError(
                "cifar100 train_samples + validation_samples cannot exceed 50000"
            )
        if self.name == "cifar100" and self.test_samples > 10_000:
            raise ConfigError("cifar100 test_samples cannot exceed 10000")
        if self.name == "cifar100" and self.validation_samples < self.classes:
            raise ConfigError(
                "cifar100 validation_samples must include at least one example per class"
            )
        if self.name == "cifar100" and round(
            self.train_samples * self.data_fraction
        ) < self.classes:
            raise ConfigError(
                "cifar100 data_fraction must retain at least one training example per class"
            )

    @property
    def active_train_samples(self) -> int:
        """Requested size of the nested, class-balanced training subset."""

        return round(self.train_samples * self.data_fraction)


@dataclass(frozen=True)
class OptimizationPlan:
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float = 0.0
    label_smoothing: float = 0.0
    optimizer: str = "adamw"
    amp: bool = False
    max_train_batches: int | None = None
    max_eval_batches: int | None = None
    gradient_clip_norm: float | None = 1.0
    eval_batch_size: int | None = None
    scheduler: str = "cosine"
    warmup_epochs: int = 0
    checkpoint_every_epochs: int = 1
    checkpoint_keep_last: int = 2

    def __post_init__(self) -> None:
        _positive_int("training.epochs", self.epochs)
        _positive_int("training.batch_size", self.batch_size)
        _positive_float("training.learning_rate", self.learning_rate)
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ConfigError("training.weight_decay must be a non-negative finite number")
        if not math.isfinite(self.label_smoothing) or not 0.0 <= self.label_smoothing < 1.0:
            raise ConfigError("training.label_smoothing must be finite and in [0, 1)")
        if self.optimizer != "adamw":
            raise ConfigError("training.optimizer currently supports only adamw")
        _optional_positive_int("training.max_train_batches", self.max_train_batches)
        _optional_positive_int("training.max_eval_batches", self.max_eval_batches)
        _optional_positive_int("training.eval_batch_size", self.eval_batch_size)
        if self.scheduler not in {"cosine", "constant"}:
            raise ConfigError("training.scheduler must be cosine or constant")
        if (
            not isinstance(self.warmup_epochs, int)
            or isinstance(self.warmup_epochs, bool)
            or self.warmup_epochs < 0
        ):
            raise ConfigError("training.warmup_epochs must be a non-negative integer")
        if self.warmup_epochs > self.epochs:
            raise ConfigError("training.warmup_epochs cannot exceed training.epochs")
        _positive_int(
            "training.checkpoint_every_epochs", self.checkpoint_every_epochs
        )
        _positive_int("training.checkpoint_keep_last", self.checkpoint_keep_last)
        if self.gradient_clip_norm is not None:
            _positive_float("training.gradient_clip_norm", self.gradient_clip_norm)

    @property
    def resolved_eval_batch_size(self) -> int:
        return self.eval_batch_size or self.batch_size


@dataclass(frozen=True)
class ModelTrainingPlan:
    name: str
    architecture: Architecture
    widths: tuple[int, ...] = (32, 64, 128)
    blocks: tuple[int, ...] = (1, 1, 1)
    patch_size: int = 4
    embed_dim: int = 128
    depth: int = 4
    heads: int = 4
    mlp_ratio: float = 2.0
    dropout: float = 0.0
    provider: str = "custom"
    pretrained: bool = False
    model_id: str | None = None
    weights: str | None = None
    freeze_backbone_epochs: int = 0
    input_size: int | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ConfigError("models.name cannot be empty")
        _safe_path_segment("models.name", self.name)
        if not isinstance(self.architecture, Architecture):
            raise ConfigError("models.architecture must be cnn or vit")
        if not self.widths or any(width <= 0 for width in self.widths):
            raise ConfigError("models.widths must contain positive integers")
        if len(self.widths) != len(self.blocks) or any(block <= 0 for block in self.blocks):
            raise ConfigError("models.blocks must contain one positive value per CNN width")
        for name in ("patch_size", "embed_dim", "depth", "heads"):
            _positive_int(f"models.{name}", getattr(self, name))
        _positive_float("models.mlp_ratio", self.mlp_ratio)
        if self.embed_dim % self.heads:
            raise ConfigError("models.embed_dim must be divisible by models.heads")
        if not 0.0 <= self.dropout < 1.0:
            raise ConfigError("models.dropout must be between 0 (inclusive) and 1 (exclusive)")
        if self.provider not in {"custom", "timm"}:
            raise ConfigError("models.provider must be custom or timm")
        for field_name in ("model_id", "weights"):
            value = getattr(self, field_name)
            if value is not None and not value.strip():
                raise ConfigError(f"models.{field_name} cannot be empty")
        if (
            not isinstance(self.freeze_backbone_epochs, int)
            or isinstance(self.freeze_backbone_epochs, bool)
            or self.freeze_backbone_epochs < 0
        ):
            raise ConfigError("models.freeze_backbone_epochs must be a non-negative integer")
        _optional_positive_int("models.input_size", self.input_size)
        if self.provider == "custom" and self.pretrained:
            raise ConfigError("models.provider=custom cannot declare pretrained=true")
        if self.provider == "custom" and self.model_id is not None:
            raise ConfigError("models.model_id is only supported for timm transfer models")
        if self.provider == "custom" and self.freeze_backbone_epochs:
            raise ConfigError("freeze_backbone_epochs is only supported for timm transfer models")
        if self.provider == "timm" and not self.pretrained:
            raise ConfigError("models.provider=timm requires pretrained=true")
        if self.provider == "timm" and self.model_id is None:
            raise ConfigError("timm models require models.model_id")
        if self.weights is not None:
            raise ConfigError(
                "models.weights overrides are not supported; the checked-in model_id "
                "selects the model-card default and its loaded state is hashed"
            )


@dataclass(frozen=True)
class TrainingSelectionPlan:
    parameter_tolerance: float = 0.05
    training_flops_tolerance: float = 0.10
    architecture_prior_strength: float = 0.0
    max_parameters: int | None = None
    max_training_flops: float | None = None
    max_latency_ms: float | None = None

    def __post_init__(self) -> None:
        for name in ("parameter_tolerance", "training_flops_tolerance"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ConfigError(f"selection.{name} must be between 0 and 1")
        if not 0.0 <= self.architecture_prior_strength <= 0.05:
            raise ConfigError("selection.architecture_prior_strength must be between 0 and 0.05")
        if self.max_parameters is not None:
            _positive_int("selection.max_parameters", self.max_parameters)
        for name in ("max_training_flops", "max_latency_ms"):
            value = getattr(self, name)
            if value is not None:
                _positive_float(f"selection.{name}", value)


@dataclass(frozen=True)
class TrainingExperimentPlan:
    experiment: TrainingProject
    data: DatasetPlan
    training: OptimizationPlan
    selection: TrainingSelectionPlan
    priorities: Priorities
    models: tuple[ModelTrainingPlan, ...]

    def __post_init__(self) -> None:
        if len(self.models) < 2:
            raise ConfigError("at least two [[models]] entries are required")
        names = [model.name for model in self.models]
        if len(names) != len(set(names)):
            raise ConfigError("model names must be unique")
        architectures = {model.architecture for model in self.models}
        if architectures != {Architecture.CNN, Architecture.VIT}:
            raise ConfigError("training plans must include at least one CNN and one ViT")
        for model in self.models:
            model_input_size = model.input_size or self.data.image_size
            if model.architecture is Architecture.VIT and model_input_size % model.patch_size:
                raise ConfigError(
                    f"model input size must be divisible by patch_size for {model.name}"
                )
            if model.freeze_backbone_epochs > self.training.epochs:
                raise ConfigError(
                    f"freeze_backbone_epochs cannot exceed training epochs for {model.name}"
                )
            if model.provider == "timm":
                supported = {
                    (Architecture.CNN, "resnet10t.c3_in1k"),
                    (Architecture.VIT, "deit_tiny_patch16_224.fb_in1k"),
                }
                if (model.architecture, model.model_id) not in supported:
                    raise ConfigError(
                        "the transfer arm supports only resnet10t.c3_in1k for CNN "
                        "and deit_tiny_patch16_224.fb_in1k for ViT"
                    )
                if self.data.name != "cifar100" or self.data.channels != 3:
                    raise ConfigError("timm transfer models require three-channel CIFAR-100")
                if model_input_size != 224:
                    raise ConfigError("the supported timm transfer models require input_size=224")
        providers = {model.provider for model in self.models}
        if len(providers) != 1:
            raise ConfigError(
                "one training plan cannot mix custom and pretrained candidates; "
                "use separate scratch and transfer studies"
            )
        input_sizes = {
            model.input_size or self.data.image_size for model in self.models
        }
        if len(input_sizes) != 1:
            raise ConfigError("all candidates in a training plan must use one model input size")

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _table(data: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = data.get(name)
    if not isinstance(value, Mapping):
        raise ConfigError(f"missing or invalid [{name}] table")
    return value


def _required(data: Mapping[str, Any], key: str, context: str) -> Any:
    if key not in data:
        raise ConfigError(f"missing required field {context}.{key}")
    return data[key]


def _reject_unknown_keys(
    data: Mapping[str, Any],
    allowed: set[str],
    context: str,
) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        rendered = ", ".join(unknown)
        raise ConfigError(f"unknown field(s) in {context}: {rendered}")


def _string(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise ConfigError(f"{name} must be a string")
    return value


def _boolean(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{name} must be a boolean")
    return value


def _integer(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ConfigError(f"{name} must be an integer")
    return value


def _number(value: Any, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ConfigError(f"{name} must be a number")
    return float(value)


def _optional_int(data: Mapping[str, Any], key: str, context: str) -> int | None:
    return _integer(data[key], f"{context}.{key}") if key in data else None


def _optional_float(data: Mapping[str, Any], key: str, context: str) -> float | None:
    return _number(data[key], f"{context}.{key}") if key in data else None


def training_plan_from_mapping(data: Mapping[str, Any]) -> TrainingExperimentPlan:
    if not isinstance(data, Mapping):
        raise ConfigError("training configuration must be a table")
    _reject_unknown_keys(
        data,
        {"experiment", "data", "training", "selection", "priorities", "models"},
        "root",
    )
    experiment_data = _table(data, "experiment")
    dataset_data = _table(data, "data")
    training_data = _table(data, "training")
    selection_data = _table(data, "selection")
    priority_data = _table(data, "priorities")
    _reject_unknown_keys(
        experiment_data,
        {"name", "seeds", "device", "deterministic"},
        "experiment",
    )
    _reject_unknown_keys(
        dataset_data,
        {
            "name",
            "root",
            "classes",
            "image_size",
            "channels",
            "train_samples",
            "validation_samples",
            "test_samples",
            "num_workers",
            "download",
            "corruption_severity",
            "split_seed",
            "data_fraction",
        },
        "data",
    )
    _reject_unknown_keys(
        training_data,
        {
            "epochs",
            "batch_size",
            "eval_batch_size",
            "learning_rate",
            "weight_decay",
            "label_smoothing",
            "optimizer",
            "amp",
            "max_train_batches",
            "max_eval_batches",
            "gradient_clip_norm",
            "scheduler",
            "warmup_epochs",
            "checkpoint_every_epochs",
            "checkpoint_keep_last",
        },
        "training",
    )
    _reject_unknown_keys(
        selection_data,
        {
            "parameter_tolerance",
            "training_flops_tolerance",
            "architecture_prior_strength",
            "max_parameters",
            "max_training_flops",
            "max_latency_ms",
        },
        "selection",
    )
    _reject_unknown_keys(
        priority_data,
        {"quality", "robustness", "calibration", "latency", "model_size"},
        "priorities",
    )
    raw_models = data.get("models")
    if not isinstance(raw_models, list):
        raise ConfigError("[[models]] entries are required")

    raw_seeds = _required(experiment_data, "seeds", "experiment")
    if not isinstance(raw_seeds, list):
        raise ConfigError("experiment.seeds must be an array")

    experiment = TrainingProject(
        name=_string(_required(experiment_data, "name", "experiment"), "experiment.name"),
        seeds=tuple(
            _integer(seed, f"experiment.seeds[{index}]")
            for index, seed in enumerate(raw_seeds)
        ),
        device=_string(experiment_data.get("device", "auto"), "experiment.device"),
        deterministic=_boolean(
            experiment_data.get("deterministic", True),
            "experiment.deterministic",
        ),
    )
    dataset_name = _string(_required(dataset_data, "name", "data"), "data.name")
    dataset_defaults: Mapping[str, int]
    if dataset_name == "cifar100":
        dataset_defaults = {
            "classes": 100,
            "image_size": 32,
            "channels": 3,
            "train_samples": 45_000,
            "validation_samples": 5_000,
            "test_samples": 10_000,
        }
    else:
        dataset_defaults = {}

    def dataset_int(key: str) -> int:
        if key in dataset_data:
            return _integer(dataset_data[key], f"data.{key}")
        if key in dataset_defaults:
            return dataset_defaults[key]
        return _integer(_required(dataset_data, key, "data"), f"data.{key}")

    dataset = DatasetPlan(
        name=dataset_name,
        root=_string(dataset_data.get("root", "datasets"), "data.root"),
        classes=dataset_int("classes"),
        image_size=dataset_int("image_size"),
        channels=dataset_int("channels"),
        train_samples=dataset_int("train_samples"),
        validation_samples=dataset_int("validation_samples"),
        test_samples=(
            _integer(dataset_data["test_samples"], "data.test_samples")
            if "test_samples" in dataset_data
            else dataset_defaults.get("test_samples", dataset_int("validation_samples"))
        ),
        num_workers=_integer(dataset_data.get("num_workers", 0), "data.num_workers"),
        download=_boolean(dataset_data.get("download", False), "data.download"),
        corruption_severity=_number(
            dataset_data.get("corruption_severity", 0.15),
            "data.corruption_severity",
        ),
        split_seed=_integer(dataset_data.get("split_seed", 4771), "data.split_seed"),
        data_fraction=_number(dataset_data.get("data_fraction", 1.0), "data.data_fraction"),
    )
    training = OptimizationPlan(
        epochs=_integer(_required(training_data, "epochs", "training"), "training.epochs"),
        batch_size=_integer(
            _required(training_data, "batch_size", "training"),
            "training.batch_size",
        ),
        learning_rate=_number(
            _required(training_data, "learning_rate", "training"),
            "training.learning_rate",
        ),
        weight_decay=_number(training_data.get("weight_decay", 0.0), "training.weight_decay"),
        label_smoothing=_number(
            training_data.get("label_smoothing", 0.0),
            "training.label_smoothing",
        ),
        optimizer=_string(training_data.get("optimizer", "adamw"), "training.optimizer"),
        amp=_boolean(training_data.get("amp", False), "training.amp"),
        max_train_batches=_optional_int(training_data, "max_train_batches", "training"),
        max_eval_batches=_optional_int(training_data, "max_eval_batches", "training"),
        gradient_clip_norm=_optional_float(training_data, "gradient_clip_norm", "training"),
        eval_batch_size=_optional_int(training_data, "eval_batch_size", "training"),
        scheduler=_string(training_data.get("scheduler", "cosine"), "training.scheduler"),
        warmup_epochs=_integer(training_data.get("warmup_epochs", 0), "training.warmup_epochs"),
        checkpoint_every_epochs=_integer(
            training_data.get("checkpoint_every_epochs", 1),
            "training.checkpoint_every_epochs",
        ),
        checkpoint_keep_last=_integer(
            training_data.get("checkpoint_keep_last", 2),
            "training.checkpoint_keep_last",
        ),
    )
    selection = TrainingSelectionPlan(
        parameter_tolerance=_number(
            selection_data.get("parameter_tolerance", 0.05),
            "selection.parameter_tolerance",
        ),
        training_flops_tolerance=_number(
            selection_data.get("training_flops_tolerance", 0.10),
            "selection.training_flops_tolerance",
        ),
        architecture_prior_strength=_number(
            selection_data.get("architecture_prior_strength", 0.0),
            "selection.architecture_prior_strength",
        ),
        max_parameters=_optional_int(selection_data, "max_parameters", "selection"),
        max_training_flops=_optional_float(
            selection_data, "max_training_flops", "selection"
        ),
        max_latency_ms=_optional_float(selection_data, "max_latency_ms", "selection"),
    )
    priorities = Priorities(
        quality=_number(_required(priority_data, "quality", "priorities"), "priorities.quality"),
        robustness=_number(
            _required(priority_data, "robustness", "priorities"),
            "priorities.robustness",
        ),
        calibration=_number(
            _required(priority_data, "calibration", "priorities"),
            "priorities.calibration",
        ),
        latency=_number(_required(priority_data, "latency", "priorities"), "priorities.latency"),
        model_size=_number(
            _required(priority_data, "model_size", "priorities"),
            "priorities.model_size",
        ),
    )

    models: list[ModelTrainingPlan] = []
    for index, item in enumerate(raw_models):
        if not isinstance(item, Mapping):
            raise ConfigError(f"models[{index}] must be a table")
        context = f"models[{index}]"
        _reject_unknown_keys(
            item,
            {
                "name",
                "architecture",
                "widths",
                "blocks",
                "patch_size",
                "embed_dim",
                "depth",
                "heads",
                "mlp_ratio",
                "dropout",
                "provider",
                "pretrained",
                "model_id",
                "weights",
                "freeze_backbone_epochs",
                "input_size",
            },
            context,
        )
        parsed_architecture = Architecture.parse(
            _string(_required(item, "architecture", context), f"{context}.architecture")
        )
        architecture_only_fields = (
            {"patch_size", "embed_dim", "depth", "heads", "mlp_ratio"}
            if parsed_architecture is Architecture.CNN
            else {"widths", "blocks"}
        )
        ignored = sorted(architecture_only_fields.intersection(item))
        if ignored:
            raise ConfigError(
                f"{context} declares field(s) unused by {parsed_architecture.value}: "
                + ", ".join(ignored)
            )
        widths = item.get("widths", [32, 64, 128])
        blocks = item.get("blocks", [1, 1, 1])
        if not isinstance(widths, list) or not isinstance(blocks, list):
            raise ConfigError(f"models[{index}].widths and blocks must be arrays")
        models.append(
            ModelTrainingPlan(
                name=_string(_required(item, "name", context), f"{context}.name"),
                architecture=parsed_architecture,
                widths=tuple(
                    _integer(value, f"{context}.widths[{position}]")
                    for position, value in enumerate(widths)
                ),
                blocks=tuple(
                    _integer(value, f"{context}.blocks[{position}]")
                    for position, value in enumerate(blocks)
                ),
                patch_size=_integer(item.get("patch_size", 4), f"{context}.patch_size"),
                embed_dim=_integer(item.get("embed_dim", 128), f"{context}.embed_dim"),
                depth=_integer(item.get("depth", 4), f"{context}.depth"),
                heads=_integer(item.get("heads", 4), f"{context}.heads"),
                mlp_ratio=_number(item.get("mlp_ratio", 2.0), f"{context}.mlp_ratio"),
                dropout=_number(item.get("dropout", 0.0), f"{context}.dropout"),
                provider=_string(item.get("provider", "custom"), f"{context}.provider"),
                pretrained=_boolean(item.get("pretrained", False), f"{context}.pretrained"),
                model_id=(
                    _string(item["model_id"], f"{context}.model_id")
                    if "model_id" in item
                    else None
                ),
                weights=(
                    _string(item["weights"], f"{context}.weights")
                    if "weights" in item
                    else None
                ),
                freeze_backbone_epochs=_integer(
                    item.get("freeze_backbone_epochs", 0),
                    f"{context}.freeze_backbone_epochs",
                ),
                input_size=(
                    _integer(item["input_size"], f"{context}.input_size")
                    if "input_size" in item
                    else None
                ),
            )
        )

    return TrainingExperimentPlan(
        experiment=experiment,
        data=dataset,
        training=training,
        selection=selection,
        priorities=priorities,
        models=tuple(models),
    )


def load_training_plan(path: str | Path) -> TrainingExperimentPlan:
    config_path = Path(path)
    try:
        with config_path.open("rb") as handle:
            data = tomllib.load(handle)
    except FileNotFoundError as exc:
        raise ConfigError(f"training configuration not found: {config_path}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid training TOML in {config_path}: {exc}") from exc
    return training_plan_from_mapping(data)
