"""PyTorch device, reproducibility, and environment helpers."""

from __future__ import annotations

import os
import platform
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

try:
    import torch
except ImportError as exc:  # pragma: no cover - exercised by the core-only install
    raise ImportError(
        "PyTorch training support is optional. Install with: "
        "python -m pip install -e '.[train]'"
    ) from exc

from .schema import ConfigError


def select_device(requested: str = "auto") -> torch.device:
    """Select an explicit, portable accelerator."""

    if requested not in {"auto", "cpu", "cuda", "mps"}:
        raise ConfigError("device must be auto, cpu, cuda, or mps")
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise ConfigError("CUDA was requested but is not available")
    if requested == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise ConfigError("MPS was requested but is not available")
    return torch.device(requested)


def set_training_reproducibility(seed: int, *, strict: bool = True) -> dict[str, Any]:
    """Seed supported RNGs and enable deterministic algorithms when requested."""

    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ConfigError("seed must be a non-negative integer")
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(strict, warn_only=not strict)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = strict

    numpy_seeded = False
    try:
        import numpy as np
    except ImportError:
        pass
    else:
        np.random.seed(seed)
        numpy_seeded = True

    return {
        "seed": seed,
        "strict_determinism": strict,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "numpy_seeded": numpy_seeded,
        # Setting PYTHONHASHSEED after interpreter startup does not change the
        # current process, so record rather than overclaim it.
        "process_python_hash_seed": os.environ.get("PYTHONHASHSEED"),
    }


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def git_manifest(repository: Path) -> dict[str, Any]:
    """Return sanitized Git provenance without hostname or username."""

    def run(*arguments: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", *arguments],
                cwd=repository,
                check=True,
                capture_output=True,
                text=True,
            )
        except (OSError, subprocess.CalledProcessError):
            return None
        return result.stdout.strip()

    commit = run("rev-parse", "HEAD")
    branch = run("branch", "--show-current")
    status = run("status", "--porcelain")
    return {
        "commit": commit,
        "branch": branch,
        "dirty": bool(status) if status is not None else None,
    }


def environment_manifest(device: torch.device) -> dict[str, Any]:
    accelerator: dict[str, Any] = {"type": device.type}
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        properties = torch.cuda.get_device_properties(index)
        accelerator.update(
            {
                "name": properties.name,
                "memory_bytes": properties.total_memory,
                "capability": [properties.major, properties.minor],
                "cuda": torch.version.cuda,
                "cudnn": torch.backends.cudnn.version(),
            }
        )
    elif device.type == "mps":
        accelerator["name"] = "Apple Metal Performance Shaders"
    else:
        accelerator["name"] = platform.processor() or platform.machine()

    torchvision_version = None
    try:
        import torchvision
    except ImportError:
        pass
    else:
        torchvision_version = torchvision.__version__

    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torchvision": torchvision_version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "logical_cpu_count": os.cpu_count(),
        "accelerator": accelerator,
    }
