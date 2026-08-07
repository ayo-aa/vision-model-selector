"""Full-state, resumable training checkpoints."""

from __future__ import annotations

import json
import os
import random
import shutil
from pathlib import Path
from typing import Any

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "PyTorch training support is optional. Install with: "
        "python -m pip install -e '.[train]'"
    ) from exc

from .schema import ConfigError
from .torch_artifacts import sha256_file, sync_file_verified


def capture_rng_state(train_generator: torch.Generator | None = None) -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "train_generator": train_generator.get_state() if train_generator is not None else None,
    }
    try:
        import numpy as np
    except ImportError:
        state["numpy"] = None
    else:
        state["numpy"] = np.random.get_state()
    return state


def restore_rng_state(
    state: dict[str, Any],
    train_generator: torch.Generator | None = None,
) -> None:
    random.setstate(state["python"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and state.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    if train_generator is not None and state.get("train_generator") is not None:
        train_generator.set_state(state["train_generator"])
    if state.get("numpy") is not None:
        try:
            import numpy as np
        except ImportError:
            pass
        else:
            np.random.set_state(state["numpy"])


def save_checkpoint(path: Path, payload: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    torch.save(payload, temporary)
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return sha256_file(path)


def load_checkpoint(path: Path, *, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    try:
        payload = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # PyTorch before weights_only was introduced
        payload = torch.load(path, map_location=map_location)
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ConfigError(f"unsupported or corrupt checkpoint: {path}")
    return payload


def validate_checkpoint(
    payload: dict[str, Any],
    *,
    git_commit: str | None,
    config_fingerprint: str,
    model_signature: str,
    split_id: str,
    force: bool = False,
) -> None:
    expected = {
        "git_commit": git_commit,
        "config_fingerprint": config_fingerprint,
        "model_signature": model_signature,
        "split_id": split_id,
    }
    mismatches = [
        f"{name}: checkpoint={payload.get(name)!r}, current={value!r}"
        for name, value in expected.items()
        if value is not None and payload.get(name) != value
    ]
    structural_mismatches = [
        mismatch
        for mismatch in mismatches
        if not mismatch.startswith("git_commit:")
    ]
    if structural_mismatches:
        raise ConfigError(
            "checkpoint is structurally incompatible: "
            + "; ".join(structural_mismatches)
        )
    if mismatches and not force:
        raise ConfigError("checkpoint is incompatible: " + "; ".join(mismatches))


def restore_training_state(
    payload: dict[str, Any],
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    train_generator: torch.Generator | None,
) -> None:
    model.load_state_dict(payload["model_state"])
    optimizer.load_state_dict(payload["optimizer_state"])
    if scheduler is not None and payload.get("scheduler_state") is not None:
        scheduler.load_state_dict(payload["scheduler_state"])
    if scaler is not None and payload.get("scaler_state") is not None:
        scaler.load_state_dict(payload["scaler_state"])
    restore_rng_state(payload["rng_state"], train_generator)


def sync_checkpoint(
    local_checkpoint: Path,
    artifact_run_dir: Path,
    *,
    epoch: int,
    metadata: dict[str, Any],
) -> Path:
    destination = artifact_run_dir / f"checkpoint-epoch-{epoch:04d}.pt"
    sync_file_verified(local_checkpoint, destination, metadata={"epoch": epoch, **metadata})
    return destination


def prune_verified_checkpoints(artifact_run_dir: Path, *, keep_last: int) -> tuple[Path, ...]:
    """Keep only the newest verified resume checkpoints and their ready files."""

    if keep_last < 0:
        raise ValueError("keep_last must be non-negative")
    verified: list[tuple[int, Path, Path]] = []
    for ready_path in artifact_run_dir.glob("checkpoint-epoch-*.pt.ready.json"):
        try:
            payload = json.loads(ready_path.read_text(encoding="utf-8"))
            checkpoint = ready_path.with_name(payload["file"])
            epoch = int(payload["epoch"])
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            continue
        if checkpoint.is_file() and checkpoint.stat().st_size == payload.get("size_bytes"):
            if sha256_file(checkpoint) == payload.get("sha256"):
                verified.append((epoch, checkpoint, ready_path))

    removed: list[Path] = []
    for _epoch, checkpoint, ready_path in sorted(verified, reverse=True)[keep_last:]:
        checkpoint.unlink(missing_ok=True)
        ready_path.unlink(missing_ok=True)
        removed.extend((checkpoint, ready_path))
    return tuple(removed)


def newest_verified_checkpoint(artifact_run_dir: Path) -> Path | None:
    candidates: list[tuple[int, Path]] = []
    for ready_path in artifact_run_dir.glob("checkpoint-epoch-*.pt.ready.json"):
        try:
            payload = json.loads(ready_path.read_text(encoding="utf-8"))
            checkpoint = ready_path.with_name(payload["file"])
            epoch = int(payload["epoch"])
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            continue
        if checkpoint.is_file() and checkpoint.stat().st_size == payload.get("size_bytes"):
            if sha256_file(checkpoint) == payload.get("sha256"):
                candidates.append((epoch, checkpoint))
    return max(candidates, default=(0, None), key=lambda item: item[0])[1]


def copy_resume_checkpoint(source: Path, run_dir: Path) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    destination = run_dir / "checkpoint-resume.pt"
    temporary = destination.with_name(f".{destination.name}.tmp")
    shutil.copy2(source, temporary)
    if sha256_file(temporary) != sha256_file(source):
        temporary.unlink(missing_ok=True)
        raise OSError(f"checksum mismatch while restoring {source}")
    os.replace(temporary, destination)
    return destination
