"""Deterministic synthetic and CIFAR-100 data adapters for training experiments."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import torch
    from torch import Tensor
    from torch.utils.data import DataLoader, Dataset, Subset
except ImportError as exc:  # pragma: no cover - exercised by the core-only install
    raise ImportError(
        "PyTorch training support is optional. Install with: "
        "python -m pip install -e '.[ml]'"
    ) from exc

from .schema import ConfigError
from .training_config import DatasetPlan


class SyntheticPatternDataset(Dataset[tuple[Tensor, int]]):
    """Learnable, index-addressable images with no global RNG dependency."""

    def __init__(
        self,
        *,
        size: int,
        classes: int,
        channels: int,
        image_size: int,
        seed: int,
    ) -> None:
        self.size = size
        self.classes = classes
        self.channels = channels
        self.image_size = image_size
        self.seed = seed

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        if not 0 <= index < self.size:
            raise IndexError(index)
        label = index % self.classes
        generator = torch.Generator().manual_seed(self.seed + index * 1_000_003)
        image = torch.rand(
            (self.channels, self.image_size, self.image_size),
            generator=generator,
            dtype=torch.float32,
        ) * 0.08

        grid = max(2, int(self.classes**0.5 + 0.999))
        cell = self.image_size // grid
        patch = max(2, cell // 2)
        row, column = divmod(label, grid)
        top = min(row * cell + cell // 4, self.image_size - patch)
        left = min(column * cell + cell // 4, self.image_size - patch)
        channel = label % self.channels
        image[channel, top : top + patch, left : left + patch] = 0.95
        if self.channels > 1:
            secondary = (channel + 1) % self.channels
            image[secondary] += 0.08 * label / max(self.classes - 1, 1)
        return image.clamp_(0.0, 1.0), label


class DeterministicNoiseDataset(Dataset[tuple[Tensor, int]]):
    """Apply repeatable Gaussian noise to another tensor dataset."""

    def __init__(
        self,
        base: Dataset[tuple[Tensor, int]],
        *,
        severity: float,
        seed: int,
        normalization_mean: tuple[float, ...] | None = None,
        normalization_std: tuple[float, ...] | None = None,
    ) -> None:
        self.base = base
        self.severity = severity
        self.seed = seed
        if (normalization_mean is None) != (normalization_std is None):
            raise ValueError("normalization mean and std must be provided together")
        self.normalization_mean = normalization_mean
        self.normalization_std = normalization_std

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        image, label = self.base[index]
        generator = torch.Generator().manual_seed(self.seed + index * 1_000_033)
        noise = torch.randn(image.shape, generator=generator, dtype=image.dtype)
        if self.normalization_mean is not None and self.normalization_std is not None:
            mean = image.new_tensor(self.normalization_mean).view(-1, 1, 1)
            std = image.new_tensor(self.normalization_std).view(-1, 1, 1)
            pixels = image * std + mean
            corrupted = ((pixels + self.severity * noise).clamp(0.0, 1.0) - mean) / std
        else:
            lower = float(image.min())
            upper = float(image.max())
            if lower == upper:
                lower, upper = lower - 1.0, upper + 1.0
            corrupted = (image + self.severity * noise).clamp(lower, upper)
        return corrupted, label


@dataclass(frozen=True)
class DatasetBundle:
    train: Dataset[tuple[Tensor, int]]
    validation: Dataset[tuple[Tensor, int]]
    test: Dataset[tuple[Tensor, int]]
    corruption: Dataset[tuple[Tensor, int]]
    split_id: str
    train_transforms: tuple[str, ...]
    eval_transforms: tuple[str, ...]
    metadata: dict[str, Any]


@dataclass(frozen=True)
class LoaderBundle:
    train: DataLoader[tuple[Tensor, Tensor]]
    validation: DataLoader[tuple[Tensor, Tensor]]
    test: DataLoader[tuple[Tensor, Tensor]]
    corruption: DataLoader[tuple[Tensor, Tensor]]
    train_generator: torch.Generator


_CIFAR100_COARSE_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("aquatic_mammals", ("beaver", "dolphin", "otter", "seal", "whale")),
    ("fish", ("aquarium_fish", "flatfish", "ray", "shark", "trout")),
    ("flowers", ("orchid", "poppy", "rose", "sunflower", "tulip")),
    ("food_containers", ("bottle", "bowl", "can", "cup", "plate")),
    (
        "fruit_and_vegetables",
        ("apple", "mushroom", "orange", "pear", "sweet_pepper"),
    ),
    (
        "household_electrical_devices",
        ("clock", "keyboard", "lamp", "telephone", "television"),
    ),
    ("household_furniture", ("bed", "chair", "couch", "table", "wardrobe")),
    ("insects", ("bee", "beetle", "butterfly", "caterpillar", "cockroach")),
    ("large_carnivores", ("bear", "leopard", "lion", "tiger", "wolf")),
    (
        "large_man-made_outdoor_things",
        ("bridge", "castle", "house", "road", "skyscraper"),
    ),
    (
        "large_natural_outdoor_scenes",
        ("cloud", "forest", "mountain", "plain", "sea"),
    ),
    (
        "large_omnivores_and_herbivores",
        ("camel", "cattle", "chimpanzee", "elephant", "kangaroo"),
    ),
    (
        "medium-sized_mammals",
        ("fox", "porcupine", "possum", "raccoon", "skunk"),
    ),
    (
        "non-insect_invertebrates",
        ("crab", "lobster", "snail", "spider", "worm"),
    ),
    ("people", ("baby", "boy", "girl", "man", "woman")),
    ("reptiles", ("crocodile", "dinosaur", "lizard", "snake", "turtle")),
    ("small_mammals", ("hamster", "mouse", "rabbit", "shrew", "squirrel")),
    (
        "trees",
        ("maple_tree", "oak_tree", "palm_tree", "pine_tree", "willow_tree"),
    ),
    ("vehicles_1", ("bicycle", "bus", "motorcycle", "pickup_truck", "train")),
    ("vehicles_2", ("lawn_mower", "rocket", "streetcar", "tank", "tractor")),
)


def _fingerprint_indices(train_indices: list[int], validation_indices: list[int]) -> str:
    encoded = json.dumps(
        {"train": train_indices, "validation": validation_indices},
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _stratified_indices(
    targets: list[int],
    *,
    train_size: int,
    validation_size: int,
    classes: int,
    seed: int,
    data_fraction: float = 1.0,
) -> tuple[list[int], list[int]]:
    if not 0.0 < data_fraction <= 1.0:
        raise ConfigError("data_fraction must be greater than 0 and at most 1")
    by_class = [
        [index for index, target in enumerate(targets) if target == class_id]
        for class_id in range(classes)
    ]

    def allocation(total: int) -> list[int]:
        quotient, remainder = divmod(total, classes)
        return [quotient + (class_id < remainder) for class_id in range(classes)]

    active_train_size = round(train_size * data_fraction)
    train_counts = allocation(active_train_size)
    full_train_counts = allocation(train_size)
    validation_counts = allocation(validation_size)
    train_indices: list[int] = []
    validation_indices: list[int] = []
    for class_id, indices in enumerate(by_class):
        class_generator = torch.Generator().manual_seed(seed + class_id * 1_000_003)
        order = torch.randperm(len(indices), generator=class_generator).tolist()
        shuffled = [indices[position] for position in order]
        validation_count = validation_counts[class_id]
        train_count = train_counts[class_id]
        full_train_count = full_train_counts[class_id]
        if validation_count + full_train_count > len(shuffled):
            raise ConfigError(
                "requested stratified split is larger than an available class"
            )
        validation_indices.extend(shuffled[:validation_count])
        train_indices.extend(shuffled[validation_count : validation_count + train_count])
    train_generator = torch.Generator().manual_seed(seed + 10_000_019)
    validation_generator = torch.Generator().manual_seed(seed + 20_000_033)
    train_order = torch.randperm(len(train_indices), generator=train_generator).tolist()
    validation_order = torch.randperm(
        len(validation_indices), generator=validation_generator
    ).tolist()
    return (
        [train_indices[position] for position in train_order],
        [validation_indices[position] for position in validation_order],
    )


def _class_counts(targets: list[int], indices: list[int], classes: int) -> list[int]:
    counts = [0] * classes
    for index in indices:
        counts[targets[index]] += 1
    return counts


def _fine_to_coarse_metadata(fine_names: list[str]) -> tuple[list[str], list[int]]:
    coarse_names = [name for name, _ in _CIFAR100_COARSE_GROUPS]
    coarse_by_fine_name = {
        fine_name: coarse_id
        for coarse_id, (_, members) in enumerate(_CIFAR100_COARSE_GROUPS)
        for fine_name in members
    }
    missing = [name for name in fine_names if name not in coarse_by_fine_name]
    if missing:
        raise ConfigError(
            "CIFAR-100 fine-label metadata contains unknown names: "
            + ", ".join(missing[:5])
        )
    return coarse_names, [coarse_by_fine_name[name] for name in fine_names]


def _synthetic_bundle(plan: DatasetPlan, split_seed: int) -> DatasetBundle:
    train = SyntheticPatternDataset(
        size=plan.train_samples,
        classes=plan.classes,
        channels=plan.channels,
        image_size=plan.image_size,
        seed=split_seed + 10_000,
    )
    validation = SyntheticPatternDataset(
        size=plan.validation_samples,
        classes=plan.classes,
        channels=plan.channels,
        image_size=plan.image_size,
        seed=split_seed + 20_000,
    )
    test = SyntheticPatternDataset(
        size=plan.test_samples,
        classes=plan.classes,
        channels=plan.channels,
        image_size=plan.image_size,
        seed=split_seed + 30_000,
    )
    corruption = DeterministicNoiseDataset(
        test,
        severity=plan.corruption_severity,
        seed=split_seed + 40_000,
    )
    split_id = (
        f"synthetic:v1:seed{split_seed}:train{plan.train_samples}:"
        f"val{plan.validation_samples}:test{plan.test_samples}"
    )
    return DatasetBundle(
        train=train,
        validation=validation,
        test=test,
        corruption=corruption,
        split_id=split_id,
        train_transforms=("seeded_pattern",),
        eval_transforms=("seeded_pattern",),
        metadata={
            "adapter": "synthetic-pattern-v1",
            "split_seed": split_seed,
            "source_image_size": plan.image_size,
            "channels": plan.channels,
        },
    )


def _cifar100_bundle(plan: DatasetPlan, split_seed: int, download: bool) -> DatasetBundle:
    try:
        from torchvision.datasets import CIFAR100
        from torchvision.transforms import v2
    except ImportError as exc:  # pragma: no cover - depends on optional environment
        raise ImportError(
            "CIFAR-100 support requires torchvision. Install with: "
            "python -m pip install -e '.[ml]'"
        ) from exc

    mean = (0.5071, 0.4867, 0.4408)
    std = (0.2675, 0.2565, 0.2761)
    train_transform = v2.Compose(
        [
            v2.ToImage(),
            v2.RandomCrop(32, padding=4),
            v2.RandomHorizontalFlip(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean, std),
        ]
    )
    eval_transform = v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean, std),
        ]
    )
    root = Path(plan.root)
    authorized_download = download or plan.download
    try:
        train_augmented = CIFAR100(
            root=str(root), train=True, transform=train_transform, download=authorized_download
        )
        train_evaluated = CIFAR100(
            root=str(root), train=True, transform=eval_transform, download=False
        )
        test_full = CIFAR100(
            root=str(root), train=False, transform=eval_transform, download=authorized_download
        )
    except RuntimeError as exc:
        if not authorized_download:
            raise ConfigError(
                "CIFAR-100 was not found locally. Re-run with --download to authorize "
                "the dataset download."
            ) from exc
        raise

    train_indices, validation_indices = _stratified_indices(
        list(train_augmented.targets),
        train_size=plan.train_samples,
        validation_size=plan.validation_samples,
        classes=plan.classes,
        seed=split_seed,
        data_fraction=plan.data_fraction,
    )
    test_indices, _ = _stratified_indices(
        list(test_full.targets),
        train_size=plan.test_samples,
        validation_size=0,
        classes=plan.classes,
        seed=split_seed + 30_000_041,
    )
    train = Subset(train_augmented, train_indices)
    validation = Subset(train_evaluated, validation_indices)
    test = Subset(test_full, test_indices)
    corruption = DeterministicNoiseDataset(
        test,
        severity=plan.corruption_severity,
        seed=split_seed + 40_000,
        normalization_mean=mean,
        normalization_std=std,
    )
    fingerprint = _fingerprint_indices(train_indices, validation_indices)
    test_fingerprint = hashlib.sha256(
        json.dumps(test_indices, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]
    fine_names = list(train_augmented.classes)
    coarse_names, fine_to_coarse = _fine_to_coarse_metadata(fine_names)
    fraction_label = format(plan.data_fraction, ".6g")
    return DatasetBundle(
        train=train,
        validation=validation,
        test=test,
        corruption=corruption,
        split_id=(
            f"cifar100:v1:stratified:seed{split_seed}:fraction{fraction_label}:"
            f"{fingerprint}"
        ),
        train_transforms=("random_crop_padding_4", "random_horizontal_flip", "normalize"),
        eval_transforms=("normalize",),
        metadata={
            "adapter": "torchvision-cifar100-v1",
            "source": "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz",
            "citation": "Krizhevsky, Learning Multiple Layers of Features from Tiny Images, 2009",
            "archive_md5": "eb9058c3a382ffc7106e4002c42a8d85",
            "train_component_md5": "16019d7e3df5f24257cddd939b257f8d",
            "test_component_md5": "f0ef6b0ae62326f3e7ffdfab6717acfc",
            "source_image_size": plan.image_size,
            "channels": plan.channels,
            "split_seed": split_seed,
            "split_fingerprint": fingerprint,
            "test_fingerprint": test_fingerprint,
            "data_fraction": plan.data_fraction,
            "configured_train_samples": plan.train_samples,
            "active_train_samples": len(train_indices),
            "validation_samples": len(validation_indices),
            "test_samples": len(test_indices),
            "train_class_counts": _class_counts(
                list(train_augmented.targets), train_indices, plan.classes
            ),
            "validation_class_counts": _class_counts(
                list(train_augmented.targets), validation_indices, plan.classes
            ),
            "test_class_counts": _class_counts(
                list(test_full.targets), test_indices, plan.classes
            ),
            "fine_label_names": fine_names,
            "coarse_label_names": coarse_names,
            "fine_to_coarse": fine_to_coarse,
            "normalization_mean": mean,
            "normalization_std": std,
            "corruption": {
                "name": "deterministic_gaussian_noise",
                "severity_pixel_std": plan.corruption_severity,
                "clamp": [0.0, 1.0],
            },
            "download_authorized": authorized_download,
        },
    )


def build_dataset_bundle(
    plan: DatasetPlan,
    *,
    split_seed: int | None = None,
    download: bool = False,
) -> DatasetBundle:
    resolved_split_seed = plan.split_seed if split_seed is None else split_seed
    if plan.name == "synthetic":
        return _synthetic_bundle(plan, resolved_split_seed)
    if plan.name == "cifar100":
        return _cifar100_bundle(plan, resolved_split_seed, download)
    raise ConfigError(f"unsupported dataset adapter: {plan.name}")


def seed_data_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    try:
        import numpy as np
    except ImportError:
        return
    np.random.seed(worker_seed)


def build_loaders(
    bundle: DatasetBundle,
    *,
    batch_size: int,
    num_workers: int,
    seed: int,
    device_type: str,
    eval_batch_size: int | None = None,
) -> LoaderBundle:
    train_generator = torch.Generator().manual_seed(seed)
    resolved_eval_batch_size = eval_batch_size or batch_size
    common = {
        "num_workers": num_workers,
        "worker_init_fn": seed_data_worker,
        "pin_memory": device_type == "cuda",
    }
    return LoaderBundle(
        train=DataLoader(
            bundle.train,
            batch_size=batch_size,
            shuffle=True,
            generator=train_generator,
            **common,
        ),
        validation=DataLoader(
            bundle.validation,
            batch_size=resolved_eval_batch_size,
            shuffle=False,
            generator=torch.Generator().manual_seed(seed + 1),
            **common,
        ),
        test=DataLoader(
            bundle.test,
            batch_size=resolved_eval_batch_size,
            shuffle=False,
            generator=torch.Generator().manual_seed(seed + 2),
            **common,
        ),
        corruption=DataLoader(
            bundle.corruption,
            batch_size=resolved_eval_batch_size,
            shuffle=False,
            generator=torch.Generator().manual_seed(seed + 3),
            **common,
        ),
        train_generator=train_generator,
    )
