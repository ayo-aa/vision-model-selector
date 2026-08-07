"""Atomic, checksum-verified experiment artifact helpers."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .schema import ConfigError


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def sync_file_verified(source: Path, destination: Path, *, metadata: dict[str, Any]) -> Path:
    """Copy to a new destination and write readiness metadata only after verification."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    shutil.copy2(source, temporary)
    source_hash = sha256_file(source)
    copied_hash = sha256_file(temporary)
    if copied_hash != source_hash:
        temporary.unlink(missing_ok=True)
        raise OSError(f"checksum mismatch while copying {source} to {destination}")
    os.replace(temporary, destination)
    ready_path = destination.with_suffix(destination.suffix + ".ready.json")
    atomic_write_json(
        ready_path,
        {
            "file": destination.name,
            "sha256": copied_hash,
            "size_bytes": destination.stat().st_size,
            **metadata,
        },
    )
    return ready_path


def _read_json_object(path: Path, *, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"{label} is missing beside a run: {path}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"could not read {label} {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ConfigError(f"{label} must be a JSON object: {path}")
    return payload


def verify_ready_file(
    path: Path,
    *,
    expected_metadata: dict[str, Any] | None = None,
    required: bool = False,
) -> None:
    """Verify a readiness sidecar when an artifact has one."""

    ready_path = path.with_suffix(path.suffix + ".ready.json")
    if not ready_path.exists():
        if required:
            raise ConfigError(f"required artifact readiness record is missing: {path}")
        return
    ready = _read_json_object(ready_path, label="artifact readiness record")
    try:
        size_bytes = path.stat().st_size
        checksum = sha256_file(path)
    except OSError as exc:
        raise ConfigError(f"could not verify artifact readiness for {path}: {exc}") from exc
    if (
        ready.get("file") != path.name
        or ready.get("size_bytes") != size_bytes
        or ready.get("sha256") != checksum
    ):
        raise ConfigError(f"artifact readiness verification failed: {path}")
    for key, expected in (expected_metadata or {}).items():
        if ready.get(key) != expected:
            raise ConfigError(
                f"artifact readiness metadata disagrees on {key}: {path}"
            )


@dataclass(frozen=True)
class CompletedRun:
    """Validated artifacts belonging to one successful training attempt."""

    run_dir: Path
    metrics: dict[str, Any]
    manifest: dict[str, Any]
    completion: dict[str, Any]
    progress: dict[str, Any]


def validate_completed_run(
    run_dir: Path,
    *,
    require_ready: bool = False,
) -> CompletedRun:
    """Validate one publishable run without loading its trusted PyTorch weights."""

    metrics_path = run_dir / "metrics.json"
    manifest_path = run_dir / "manifest.json"
    completion_path = run_dir / "RUN_COMPLETE.json"
    progress_path = run_dir / "RUN_IN_PROGRESS.json"
    metrics = _read_json_object(metrics_path, label="run metrics")
    manifest = _read_json_object(manifest_path, label="run manifest")
    completion = _read_json_object(completion_path, label="completion marker")
    progress = _read_json_object(progress_path, label="attempt marker")

    attempt_ids = {
        metrics.get("attempt_id"),
        manifest.get("attempt_id"),
        completion.get("attempt_id"),
        progress.get("attempt_id"),
    }
    if None in attempt_ids or len(attempt_ids) != 1:
        raise ConfigError(
            f"run artifacts do not belong to one completed attempt: {run_dir}"
        )
    attempt_id = next(iter(attempt_ids))
    if not isinstance(attempt_id, str) or not attempt_id:
        raise ConfigError(f"run attempt ID must be a non-empty string: {run_dir}")
    if completion.get("complete") is not True or completion.get("metrics") != metrics_path.name:
        raise ConfigError(f"run does not have a valid completion marker: {run_dir}")

    best_model_name = completion.get("best_model")
    if (
        not isinstance(best_model_name, str)
        or Path(best_model_name).name != best_model_name
        or not (run_dir / best_model_name).is_file()
    ):
        raise ConfigError(f"completed run is missing its declared inference weights: {run_dir}")

    git = manifest.get("git")
    if not isinstance(git, dict) or git.get("dirty") is not False:
        raise ConfigError(f"publishable results require a clean Git checkout: {run_dir}")
    git_commit = git.get("commit")
    if not isinstance(git_commit, str) or not git_commit:
        raise ConfigError(f"publishable results require a recorded Git commit: {run_dir}")

    for field in (
        "experiment",
        "candidate",
        "architecture",
        "seed",
        "config_fingerprint",
        "model_signature",
        "split_id",
    ):
        if metrics.get(field) is None:
            raise ConfigError(f"run metrics are missing {field}: {run_dir}")
        if manifest.get(field) != metrics.get(field):
            raise ConfigError(f"run manifest and metrics disagree on {field}: {run_dir}")
    for field in ("experiment", "candidate", "seed", "config_fingerprint"):
        if progress.get(field) != metrics.get(field):
            raise ConfigError(f"attempt marker and metrics disagree on {field}: {run_dir}")
    if not isinstance(metrics.get("evaluation_contract"), dict):
        raise ConfigError(f"run metrics are missing an evaluation contract: {run_dir}")
    if manifest.get("evaluation_contract") != metrics["evaluation_contract"]:
        raise ConfigError(f"run manifest and metrics use different preprocessing: {run_dir}")
    if not isinstance(metrics.get("pretrained"), dict):
        raise ConfigError(f"run metrics are missing pretrained provenance: {run_dir}")
    if manifest.get("pretrained") != metrics["pretrained"]:
        raise ConfigError(
            f"run manifest and metrics disagree on pretrained provenance: {run_dir}"
        )
    if git_commit != metrics.get("git_commit"):
        raise ConfigError(f"run manifest and metrics disagree on Git commit: {run_dir}")
    if progress.get("git_commit") != git_commit:
        raise ConfigError(f"attempt marker and manifest disagree on Git commit: {run_dir}")
    if (
        completion.get("best_epoch") is not None
        and completion.get("best_epoch") != metrics.get("best_epoch")
    ):
        raise ConfigError(f"completion marker and metrics disagree on best epoch: {run_dir}")

    expected_metadata = {
        "attempt_id": attempt_id,
        "git_commit": git_commit,
        "config_fingerprint": metrics.get("config_fingerprint"),
    }
    for artifact in (
        metrics_path,
        manifest_path,
        completion_path,
        progress_path,
        run_dir / best_model_name,
    ):
        verify_ready_file(
            artifact,
            expected_metadata=expected_metadata,
            required=require_ready,
        )
    for optional_name in ("resolved_config.json", "history.json"):
        optional_path = run_dir / optional_name
        if optional_path.exists():
            verify_ready_file(
                optional_path,
                expected_metadata=expected_metadata,
                required=require_ready,
            )
    resolved_path = run_dir / "resolved_config.json"
    if resolved_path.exists():
        resolved = _read_json_object(resolved_path, label="resolved run configuration")
        if resolved.get("attempt_id") != attempt_id:
            raise ConfigError(
                f"resolved configuration belongs to a different attempt: {run_dir}"
            )

    failure_path = run_dir / "failure.json"
    if failure_path.exists():
        failure = _read_json_object(failure_path, label="failure marker")
        failure_attempt = failure.get("attempt_id")
        if failure_attempt is None or failure_attempt == attempt_id:
            raise ConfigError(f"completed run also records a failure for its attempt: {run_dir}")

    return CompletedRun(
        run_dir=run_dir,
        metrics=metrics,
        manifest=manifest,
        completion=completion,
        progress=progress,
    )


def find_completed_run(root: Path) -> CompletedRun:
    """Resolve exactly one metrics directory below ``root`` and validate it."""

    metrics_paths = sorted(root.rglob("metrics.json"))
    if len(metrics_paths) != 1:
        raise ConfigError(
            f"expected exactly one metrics.json below {root}; found {len(metrics_paths)}"
        )
    return validate_completed_run(metrics_paths[0].parent)


def export_result_bundle(run_dir: Path, output: Path) -> Path:
    """Create a small Git-safe bundle without checkpoints or raw profiler traces."""

    completed = find_completed_run(run_dir)
    run_dir = completed.run_dir
    allowed = {
        "resolved_config.json",
        "manifest.json",
        "history.json",
        "metrics.json",
        "RUN_IN_PROGRESS.json",
        "RUN_COMPLETE.json",
    }
    files = [path for path in run_dir.iterdir() if path.is_file() and path.name in allowed]
    if not files:
        raise FileNotFoundError(f"no result artifacts were found in {run_dir}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(files):
            archive.write(path, path.relative_to(run_dir))
        checksums = {str(path.relative_to(run_dir)): sha256_file(path) for path in files}
        archive.writestr("artifact_manifest.json", json.dumps(checksums, indent=2, sort_keys=True))
    os.replace(temporary, output)
    return output
