"""End-to-end, resumable PyTorch training for the M2 experiments."""

from __future__ import annotations

import math
import os
import statistics
import time
import uuid
from contextlib import nullcontext, suppress
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Iterable

# This must be present before a CUDA context is initialized. Strict deterministic
# CUDA matrix multiplication otherwise fails for the custom attention path.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

try:
    import torch
    from torch import Tensor, nn
    from torch.nn import functional as F
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "PyTorch training support is optional. Install with: "
        "python -m pip install -e '.[train]'"
    ) from exc

from .schema import ConfigError
from .torch_artifacts import atomic_write_json, sync_file_verified
from .torch_budget import (
    ModelBudget,
    estimate_forward_macs,
    estimated_training_flops,
    model_signature,
)
from .torch_checkpoint import (
    capture_rng_state,
    copy_resume_checkpoint,
    load_checkpoint,
    newest_verified_checkpoint,
    prune_verified_checkpoints,
    restore_training_state,
    save_checkpoint,
    sync_checkpoint,
    validate_checkpoint,
)
from .torch_data import DatasetBundle, LoaderBundle, build_dataset_bundle, build_loaders
from .torch_metrics import ClassificationMetrics, classification_metrics
from .torch_models import build_torch_model
from .torch_pretrained import (
    build_pretrained_model,
    classifier_module,
    set_backbone_trainable,
)
from .torch_runtime import (
    environment_manifest,
    git_manifest,
    select_device,
    set_training_reproducibility,
    synchronize,
)
from .training_config import (
    ModelTrainingPlan,
    TrainingExperimentPlan,
    pretrained_identity,
)


def _model_plan(plan: TrainingExperimentPlan, name: str) -> ModelTrainingPlan:
    for candidate in plan.models:
        if candidate.name == name:
            return candidate
    raise ConfigError(f"unknown training candidate: {name}")


def build_model_for_training(
    plan: TrainingExperimentPlan,
    candidate: ModelTrainingPlan,
) -> tuple[nn.Module, dict[str, Any]]:
    input_size = candidate.input_size or plan.data.image_size
    if candidate.provider == "custom":
        if candidate.pretrained:
            raise ConfigError("custom models cannot declare pretrained=true without a provider")
        return (
            build_torch_model(
                candidate,
                channels=plan.data.channels,
                classes=plan.data.classes,
                image_size=input_size,
            ),
            {"provider": "custom", "pretrained": False},
        )
    pretrained = build_pretrained_model(
        candidate,
        channels=plan.data.channels,
        classes=plan.data.classes,
    )
    return pretrained.model, pretrained.provenance


def _autocast(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def _grad_scaler(enabled: bool):
    if not enabled:
        return None
    try:
        return torch.amp.GradScaler("cuda", enabled=True)
    except (AttributeError, TypeError):  # older supported PyTorch
        return torch.cuda.amp.GradScaler(enabled=True)


def _classification_loss(
    logits: Tensor,
    targets: Tensor,
    *,
    label_smoothing: float = 0.0,
) -> Tensor:
    """Cross entropy expressed without CUDA's nondeterministic NLLLoss kernel."""

    log_probabilities = F.log_softmax(logits, dim=1)
    negative_log_likelihood = -log_probabilities.gather(1, targets[:, None]).mean()
    if label_smoothing == 0.0:
        return negative_log_likelihood
    uniform_cross_entropy = -log_probabilities.mean(dim=1).mean()
    return (
        (1.0 - label_smoothing) * negative_log_likelihood
        + label_smoothing * uniform_cross_entropy
    )


def _prepare_inputs(
    images: Tensor,
    *,
    candidate: ModelTrainingPlan,
    dataset: DatasetBundle,
) -> Tensor:
    input_size = candidate.input_size or images.shape[-1]
    if candidate.provider == "custom" and not candidate.pretrained:
        if tuple(images.shape[-2:]) != (input_size, input_size):
            images = F.interpolate(
                images,
                size=(input_size, input_size),
                mode="bilinear",
                align_corners=False,
            )
        return images

    # The CIFAR adapter emits CIFAR-normalized tensors. Transfer models expect
    # ImageNet normalization, so reverse the first normalization before resize.
    mean = images.new_tensor(dataset.metadata["normalization_mean"]).view(1, -1, 1, 1)
    std = images.new_tensor(dataset.metadata["normalization_std"]).view(1, -1, 1, 1)
    images = images * std + mean
    images = F.interpolate(
        images,
        size=(input_size, input_size),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    )
    imagenet_mean = images.new_tensor((0.485, 0.456, 0.406)).view(1, -1, 1, 1)
    imagenet_std = images.new_tensor((0.229, 0.224, 0.225)).view(1, -1, 1, 1)
    return (images - imagenet_mean) / imagenet_std


def _scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    scheduler_name: str,
    total_steps: int,
    warmup_steps: int,
):
    if scheduler_name == "constant":
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _step: 1.0)

    def multiplier(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return (step + 1) / warmup_steps
        remaining = max(total_steps - warmup_steps, 1)
        progress = min(max((step - warmup_steps) / remaining, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def _train_epoch(
    model: nn.Module,
    loader: Iterable[tuple[Tensor, Tensor]],
    *,
    candidate: ModelTrainingPlan,
    dataset: DatasetBundle,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    device: torch.device,
    amp_enabled: bool,
    gradient_clip_norm: float | None,
    label_smoothing: float,
    max_batches: int | None,
    backbone_frozen: bool,
) -> tuple[float, int, int]:
    model.train()
    if backbone_frozen:
        model.eval()
        classifier_module(model).train()
    total_loss = 0.0
    examples = 0
    steps = 0
    for batch_index, (images, targets) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        images = _prepare_inputs(
            images.to(device, non_blocking=device.type == "cuda"),
            candidate=candidate,
            dataset=dataset,
        )
        targets = targets.to(device, non_blocking=device.type == "cuda")
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, amp_enabled):
            logits = model(images)
            loss = _classification_loss(
                logits,
                targets,
                label_smoothing=label_smoothing,
            )
        if scaler is not None:
            scaler.scale(loss).backward()
            if gradient_clip_norm is not None:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if gradient_clip_norm is not None:
                nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
            optimizer.step()
        scheduler.step()
        batch_examples = targets.numel()
        total_loss += float(loss.detach().item()) * batch_examples
        examples += batch_examples
        steps += 1
    if not examples:
        raise ConfigError("training loader produced no examples")
    return total_loss / examples, examples, steps


def _evaluate(
    model: nn.Module,
    loader: Iterable[tuple[Tensor, Tensor]],
    *,
    candidate: ModelTrainingPlan,
    dataset: DatasetBundle,
    device: torch.device,
    amp_enabled: bool,
    max_batches: int | None,
) -> tuple[ClassificationMetrics, float]:
    model.eval()
    logits_parts: list[Tensor] = []
    target_parts: list[Tensor] = []
    started = time.perf_counter()
    with torch.inference_mode():
        for batch_index, (images, targets) in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            images = _prepare_inputs(
                images.to(device, non_blocking=device.type == "cuda"),
                candidate=candidate,
                dataset=dataset,
            )
            with _autocast(device, amp_enabled):
                logits = model(images)
            logits_parts.append(logits.float().cpu())
            target_parts.append(targets.long().cpu())
    synchronize(device)
    duration = time.perf_counter() - started
    if not logits_parts:
        raise ConfigError("evaluation loader produced no examples")
    coarse_mapping = dataset.metadata.get("fine_to_coarse")
    metrics = classification_metrics(
        torch.cat(logits_parts),
        torch.cat(target_parts),
        coarse_mapping=coarse_mapping,
    )
    return metrics, duration


def _measure_latency(
    model: nn.Module,
    sample: Tensor,
    *,
    candidate: ModelTrainingPlan,
    dataset: DatasetBundle,
    device: torch.device,
    amp_enabled: bool,
) -> dict[str, Any]:
    model.eval()
    sample = sample.unsqueeze(0)
    warmups = 3 if device.type == "cpu" else 10
    repeats = 10 if device.type == "cpu" else 50
    with torch.inference_mode():
        for _ in range(warmups):
            prepared = _prepare_inputs(
                sample.to(device),
                candidate=candidate,
                dataset=dataset,
            )
            with _autocast(device, amp_enabled):
                model(prepared)
        synchronize(device)
        measurements: list[float] = []
        for _ in range(repeats):
            synchronize(device)
            started = time.perf_counter()
            prepared = _prepare_inputs(
                sample.to(device),
                candidate=candidate,
                dataset=dataset,
            )
            with _autocast(device, amp_enabled):
                model(prepared)
            synchronize(device)
            measurements.append((time.perf_counter() - started) * 1000.0)
    ordered = sorted(measurements)
    p95_index = min(math.ceil(0.95 * len(ordered)) - 1, len(ordered) - 1)
    return {
        "scope": "post_dataset_tensor_transfer_adapter_and_model_forward",
        "includes_model_input_resize": True,
        "excludes_dataset_decode_and_cpu_transforms": True,
        "batch_size": 1,
        "repeats": repeats,
        "p50_ms": statistics.median(ordered),
        "p95_ms": ordered[p95_index],
    }


def _compact_metrics(metrics: ClassificationMetrics) -> dict[str, Any]:
    payload = metrics.as_dict()
    payload.pop("per_class_accuracy", None)
    return payload


def _evaluation_contract(
    candidate: ModelTrainingPlan,
    dataset: DatasetBundle,
    *,
    input_size: int,
) -> dict[str, Any]:
    train_transforms = list(dataset.train_transforms)
    eval_transforms = list(dataset.eval_transforms)
    if candidate.provider == "custom" and input_size != dataset.metadata.get(
        "source_image_size"
    ):
        resize = f"bilinear_resize_{input_size}"
        train_transforms.append(resize)
        eval_transforms.append(resize)
    elif candidate.provider == "timm":
        model_transforms = [
            "cifar100_denormalize",
            f"bicubic_resize_{input_size}",
            "imagenet_normalize",
        ]
        train_transforms.extend(model_transforms)
        eval_transforms.extend(model_transforms)
    return {
        "source_image_size": dataset.metadata.get("source_image_size"),
        "model_input_size": input_size,
        "channels": dataset.metadata.get("channels"),
        "train_transforms": train_transforms,
        "eval_transforms": eval_transforms,
    }


def _run_path(root: Path, plan: TrainingExperimentPlan, candidate: str, seed: int) -> Path:
    return root / plan.experiment.name / candidate / f"seed-{seed}"


def run_training(
    plan: TrainingExperimentPlan,
    *,
    candidate_name: str,
    seed: int,
    output_dir: Path,
    artifact_dir: Path | None = None,
    device_override: str | None = None,
    download: bool = False,
    resume: str = "auto",
    force_resume: bool = False,
    progress: Callable[[str], None] | None = None,
) -> Path:
    """Train one candidate/seed and return its local run directory."""

    if seed not in plan.experiment.seeds:
        raise ConfigError(f"seed {seed} is not predeclared in experiment.seeds")
    candidate = _model_plan(plan, candidate_name)
    device = select_device(device_override or plan.experiment.device)
    emit = progress or (lambda _message: None)
    emit(
        f"Starting {candidate.name}, seed {seed}, on {device.type} "
        f"for {plan.training.epochs} epoch(s)."
    )
    reproducibility = set_training_reproducibility(
        seed,
        strict=plan.experiment.deterministic,
    )
    run_dir = _run_path(output_dir, plan, candidate.name, seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    artifact_run_dir = (
        _run_path(artifact_dir, plan, candidate.name, seed) if artifact_dir is not None else None
    )

    repository = Path(__file__).resolve().parents[2]
    git = git_manifest(repository)
    attempt_id = uuid.uuid4().hex
    stale_names = ["RUN_COMPLETE.json", "metrics.json", "best_model.pt", "failure.json"]
    if resume == "none":
        stale_names.extend(("checkpoint-latest.pt", "checkpoint-resume.pt"))
    for stale_name in stale_names:
        (run_dir / stale_name).unlink(missing_ok=True)
    in_progress = {
        "schema_version": 1,
        "attempt_id": attempt_id,
        "experiment": plan.experiment.name,
        "candidate": candidate.name,
        "seed": seed,
        "config_fingerprint": plan.fingerprint,
        "git_commit": git.get("commit"),
    }
    atomic_write_json(run_dir / "RUN_IN_PROGRESS.json", in_progress)
    resolved = {
        "attempt_id": attempt_id,
        "plan": asdict(plan),
        "candidate": asdict(candidate),
        "seed": seed,
        "device_override": device_override,
    }
    atomic_write_json(run_dir / "resolved_config.json", resolved)

    try:
        if artifact_run_dir is not None:
            sync_file_verified(
                run_dir / "RUN_IN_PROGRESS.json",
                artifact_run_dir / "RUN_IN_PROGRESS.json",
                metadata={
                    "attempt_id": attempt_id,
                    "git_commit": git.get("commit"),
                    "config_fingerprint": plan.fingerprint,
                },
            )
            if resume == "none":
                prune_verified_checkpoints(artifact_run_dir, keep_last=0)
        dataset = build_dataset_bundle(plan.data, download=download)
        loaders: LoaderBundle = build_loaders(
            dataset,
            batch_size=plan.training.batch_size,
            eval_batch_size=plan.training.resolved_eval_batch_size,
            num_workers=plan.data.num_workers,
            seed=seed,
            device_type=device.type,
        )
        model, pretrained_provenance = build_model_for_training(plan, candidate)
        input_size = candidate.input_size or plan.data.image_size
        budget: ModelBudget = estimate_forward_macs(
            model,
            channels=plan.data.channels,
            image_size=input_size,
        )
        signature = model_signature(model)
        emit(
            f"Model budget: {budget.parameters:,} parameters and "
            f"{budget.forward_macs:,} forward MACs."
        )
        examples_per_epoch = len(dataset.train)
        if plan.training.max_train_batches is not None:
            examples_per_epoch = min(
                examples_per_epoch,
                plan.training.max_train_batches * plan.training.batch_size,
            )
        planned_examples = examples_per_epoch * plan.training.epochs
        planned_training_flops = estimated_training_flops(
            budget.forward_macs,
            planned_examples,
        )
        if (
            plan.selection.max_parameters is not None
            and budget.parameters > plan.selection.max_parameters
        ):
            raise ConfigError(
                f"{candidate.name} has {budget.parameters:,} parameters, exceeding "
                f"the configured limit {plan.selection.max_parameters:,}"
            )
        if (
            plan.selection.max_training_flops is not None
            and planned_training_flops > plan.selection.max_training_flops
        ):
            raise ConfigError(
                f"{candidate.name} is planned for {planned_training_flops:,} training FLOPs, "
                f"exceeding the configured limit {plan.selection.max_training_flops:,.0f}"
            )
        model.to(device)
        amp_enabled = plan.training.amp and device.type == "cuda"
        if amp_enabled:
            torch.cuda.reset_peak_memory_stats(device)

        if candidate.freeze_backbone_epochs:
            set_backbone_trainable(model, trainable=False)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=plan.training.learning_rate,
            weight_decay=plan.training.weight_decay,
        )
        steps_per_epoch = len(loaders.train)
        if plan.training.max_train_batches is not None:
            steps_per_epoch = min(steps_per_epoch, plan.training.max_train_batches)
        scheduler = _scheduler(
            optimizer,
            scheduler_name=plan.training.scheduler,
            total_steps=max(plan.training.epochs * steps_per_epoch, 1),
            warmup_steps=plan.training.warmup_epochs * steps_per_epoch,
        )
        scaler = _grad_scaler(amp_enabled)

        current_environment = environment_manifest(device)
        evaluation_contract = _evaluation_contract(
            candidate,
            dataset,
            input_size=input_size,
        )
        manifest = {
            "schema_version": 1,
            "attempt_id": attempt_id,
            "experiment": plan.experiment.name,
            "candidate": candidate.name,
            "architecture": candidate.architecture.value,
            "seed": seed,
            "config_fingerprint": plan.fingerprint,
            "model_signature": signature,
            "git": git,
            "dataset": dataset.metadata,
            "split_id": dataset.split_id,
            "evaluation_contract": evaluation_contract,
            "budget": budget.as_dict()
            | {
                "planned_examples": planned_examples,
                "planned_training_flops": planned_training_flops,
            },
            "pretrained": pretrained_provenance,
            "reproducibility": reproducibility,
            "environment": current_environment,
            "precision": "float16-autocast" if amp_enabled else "float32",
        }
        atomic_write_json(run_dir / "manifest.json", manifest)

        start_epoch = 0
        global_step = 0
        best_accuracy = -1.0
        best_epoch = -1
        best_model_state: dict[str, Tensor] | None = None
        history: list[dict[str, Any]] = []
        cumulative_wall_time_before_resume = 0.0
        session_environments: list[dict[str, Any]] = [current_environment]
        if resume != "none":
            explicit = Path(resume) if resume != "auto" else None
            local_latest = run_dir / "checkpoint-latest.pt"
            if explicit is not None and not explicit.is_file():
                raise ConfigError(f"explicit resume checkpoint was not found: {explicit}")
            sources: list[Path] = []
            if explicit is not None:
                sources.append(explicit)
            else:
                if local_latest.is_file():
                    sources.append(local_latest)
                if artifact_run_dir is not None:
                    remote = newest_verified_checkpoint(artifact_run_dir)
                    if remote is not None:
                        sources.append(remote)

            checkpoint: dict[str, Any] | None = None
            source: Path | None = None
            errors: list[str] = []
            for candidate_source in sources:
                try:
                    copied_source = (
                        copy_resume_checkpoint(candidate_source, run_dir)
                        if artifact_run_dir is not None
                        and candidate_source.parent == artifact_run_dir
                        else candidate_source
                    )
                    loaded = load_checkpoint(copied_source, map_location="cpu")
                    validate_checkpoint(
                        loaded,
                        git_commit=git.get("commit"),
                        config_fingerprint=plan.fingerprint,
                        model_signature=signature,
                        split_id=dataset.split_id,
                        force=force_resume,
                    )
                except Exception as exc:
                    errors.append(f"{candidate_source}: {type(exc).__name__}: {exc}")
                    if explicit is not None:
                        raise
                    emit(f"Ignoring unusable auto-resume checkpoint {candidate_source}: {exc}")
                    continue
                checkpoint = loaded
                source = copied_source
                break

            if sources and checkpoint is None:
                raise ConfigError("no compatible resume checkpoint was usable: " + "; ".join(errors))
            if checkpoint is not None and source is not None:
                if checkpoint.get("pretrained_identity") != pretrained_identity(
                    pretrained_provenance
                ):
                    raise ConfigError(
                        "checkpoint pretrained-weight provenance differs from the "
                        "currently resolved model source"
                    )
                restore_training_state(
                    checkpoint,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    train_generator=loaders.train_generator,
                )
                start_epoch = int(checkpoint["epoch"]) + 1
                global_step = int(checkpoint["global_step"])
                best_accuracy = float(checkpoint["best_accuracy"])
                best_epoch = int(checkpoint["best_epoch"])
                best_model_state = checkpoint.get("best_model_state")
                history = list(checkpoint.get("history", []))
                cumulative_wall_time_before_resume = float(
                    checkpoint.get("cumulative_wall_time_seconds", 0.0)
                )
                session_environments = list(checkpoint.get("session_environments", []))
                session_environments.append(current_environment)
                if start_epoch >= plan.training.epochs:
                    emit(
                        f"Resumed from {source}; all training epochs are complete, "
                        "so final evaluation will be regenerated."
                    )
                else:
                    emit(
                        f"Resumed from {source} after epoch {start_epoch}; "
                        f"continuing at epoch {start_epoch + 1}."
                    )

        if (
            candidate.freeze_backbone_epochs
            and start_epoch >= candidate.freeze_backbone_epochs
        ):
            set_backbone_trainable(model, trainable=True)
        if history:
            atomic_write_json(run_dir / "history.json", history)

        started = time.perf_counter()
        examples_seen = sum(int(item.get("train_examples", 0)) for item in history)
        for epoch in range(start_epoch, plan.training.epochs):
            emit(f"Epoch {epoch + 1}/{plan.training.epochs}: training...")
            if candidate.freeze_backbone_epochs and epoch == candidate.freeze_backbone_epochs:
                set_backbone_trainable(model, trainable=True)
            synchronize(device)
            training_started = time.perf_counter()
            train_loss, train_examples, epoch_steps = _train_epoch(
                model,
                loaders.train,
                candidate=candidate,
                dataset=dataset,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                device=device,
                amp_enabled=amp_enabled,
                gradient_clip_norm=plan.training.gradient_clip_norm,
                label_smoothing=plan.training.label_smoothing,
                max_batches=plan.training.max_train_batches,
                backbone_frozen=epoch < candidate.freeze_backbone_epochs,
            )
            synchronize(device)
            training_seconds = time.perf_counter() - training_started
            global_step += epoch_steps
            examples_seen += train_examples
            validation, validation_seconds = _evaluate(
                model,
                loaders.validation,
                candidate=candidate,
                dataset=dataset,
                device=device,
                amp_enabled=amp_enabled,
                max_batches=plan.training.max_eval_batches,
            )
            if validation.top1_accuracy > best_accuracy:
                best_accuracy = validation.top1_accuracy
                best_epoch = epoch
                best_model_state = {
                    name: value.detach().cpu().clone()
                    for name, value in model.state_dict().items()
                }
            history.append(
                {
                    "epoch": epoch,
                    "global_step": global_step,
                    "train_loss": train_loss,
                    "train_examples": train_examples,
                    "training_seconds": training_seconds,
                    "training_examples_per_second": train_examples / training_seconds,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "validation": _compact_metrics(validation),
                    "validation_seconds": validation_seconds,
                }
            )
            atomic_write_json(run_dir / "history.json", history)
            emit(
                f"Epoch {epoch + 1}/{plan.training.epochs}: "
                f"train loss {train_loss:.4f}, validation top-1 "
                f"{validation.top1_accuracy:.2%}."
            )

            if (epoch + 1) % plan.training.checkpoint_every_epochs == 0:
                payload = {
                    "schema_version": 1,
                    "kind": "full-training-state",
                    "attempt_id": attempt_id,
                    "epoch": epoch,
                    "global_step": global_step,
                    "best_accuracy": best_accuracy,
                    "best_epoch": best_epoch,
                    "model_state": model.state_dict(),
                    "best_model_state": best_model_state,
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "scaler_state": scaler.state_dict() if scaler is not None else None,
                    "rng_state": capture_rng_state(loaders.train_generator),
                    "history": history,
                    "git_commit": git.get("commit"),
                    "config_fingerprint": plan.fingerprint,
                    "model_signature": signature,
                    "split_id": dataset.split_id,
                    "cumulative_wall_time_seconds": (
                        cumulative_wall_time_before_resume
                        + time.perf_counter()
                        - started
                    ),
                    "session_environments": session_environments,
                    "pretrained_provenance": pretrained_provenance,
                    "pretrained_identity": pretrained_identity(pretrained_provenance),
                }
                checkpoint_path = run_dir / "checkpoint-latest.pt"
                save_checkpoint(checkpoint_path, payload)
                if artifact_run_dir is not None:
                    sync_checkpoint(
                        checkpoint_path,
                        artifact_run_dir,
                        epoch=epoch,
                        metadata={
                            "git_commit": git.get("commit"),
                            "config_fingerprint": plan.fingerprint,
                            "model_signature": signature,
                            "split_id": dataset.split_id,
                            "attempt_id": attempt_id,
                        },
                    )
                    prune_verified_checkpoints(
                        artifact_run_dir,
                        keep_last=plan.training.checkpoint_keep_last,
                    )

        if best_model_state is None:
            raise ConfigError("training completed without a validation checkpoint")
        model.load_state_dict(best_model_state)
        emit("Evaluating the clean test set...")
        test_metrics, test_seconds = _evaluate(
            model,
            loaders.test,
            candidate=candidate,
            dataset=dataset,
            device=device,
            amp_enabled=amp_enabled,
            max_batches=plan.training.max_eval_batches,
        )
        emit("Evaluating the configured corrupted-image test set...")
        corruption_metrics, corruption_seconds = _evaluate(
            model,
            loaders.corruption,
            candidate=candidate,
            dataset=dataset,
            device=device,
            amp_enabled=amp_enabled,
            max_batches=plan.training.max_eval_batches,
        )
        emit("Measuring inference latency...")
        sample, _ = dataset.test[0]
        latency = _measure_latency(
            model,
            sample,
            candidate=candidate,
            dataset=dataset,
            device=device,
            amp_enabled=amp_enabled,
        )
        session_elapsed = time.perf_counter() - started
        elapsed = cumulative_wall_time_before_resume + session_elapsed
        training_flops = estimated_training_flops(budget.forward_macs, examples_seen)
        measured_training_seconds = sum(
            float(item.get("training_seconds", 0.0)) for item in history
        )
        if measured_training_seconds <= 0.0:
            raise ConfigError("training throughput could not be measured")
        peak_memory = (
            int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
        )
        metrics_payload = {
            "schema_version": 1,
            "attempt_id": attempt_id,
            "experiment": plan.experiment.name,
            "candidate": candidate.name,
            "architecture": candidate.architecture.value,
            "seed": seed,
            "best_epoch": best_epoch,
            "best_validation_accuracy": best_accuracy,
            "test": test_metrics.as_dict(),
            "corruption": corruption_metrics.as_dict(),
            "test_seconds": test_seconds,
            "corruption_seconds": corruption_seconds,
            "latency": latency,
            "parameters": budget.parameters,
            "forward_macs": budget.forward_macs,
            "training_flops_estimate": training_flops,
            "training_flops_method": "6 * forward_MACs * examples_seen",
            "examples_seen": examples_seen,
            "optimizer_steps": global_step,
            "throughput": {
                "scope": "training-only",
                "examples": examples_seen,
                "seconds": measured_training_seconds,
                "examples_per_second": examples_seen / measured_training_seconds,
            },
            "wall_time_seconds": elapsed,
            "final_session_wall_time_seconds": session_elapsed,
            "training_sessions": session_environments,
            "peak_accelerator_memory_bytes": peak_memory,
            "peak_accelerator_memory_scope": "final_session",
            "split_id": dataset.split_id,
            "config_fingerprint": plan.fingerprint,
            "model_signature": signature,
            "git_commit": git.get("commit"),
            "hardware_fingerprint": manifest["environment"],
            "evaluation_contract": evaluation_contract,
            "pretrained": pretrained_provenance,
            "training_truncated": plan.training.max_train_batches is not None,
            "evaluation_truncated": plan.training.max_eval_batches is not None,
        }
        atomic_write_json(run_dir / "metrics.json", metrics_payload)
        save_checkpoint(
            run_dir / "best_model.pt",
            {
                "schema_version": 1,
                "kind": "inference-weights",
                "attempt_id": attempt_id,
                "model_state": best_model_state,
                "candidate": asdict(candidate),
                "classes": plan.data.classes,
                "model_signature": signature,
                "config_fingerprint": plan.fingerprint,
                "git_commit": git.get("commit"),
            },
        )
        completion = {
            "schema_version": 1,
            "attempt_id": attempt_id,
            "complete": True,
            "metrics": "metrics.json",
            "best_model": "best_model.pt",
            "best_epoch": best_epoch,
        }
        atomic_write_json(run_dir / "RUN_COMPLETE.json", completion)

        if artifact_run_dir is not None:
            for name in (
                "resolved_config.json",
                "manifest.json",
                "history.json",
                "metrics.json",
                "best_model.pt",
                "RUN_COMPLETE.json",
            ):
                source = run_dir / name
                if source.exists():
                    sync_file_verified(
                        source,
                        artifact_run_dir / name,
                        metadata={
                            "attempt_id": attempt_id,
                            "git_commit": git.get("commit"),
                            "config_fingerprint": plan.fingerprint,
                        },
                    )
        emit(
            f"Finished {candidate.name}, seed {seed}: test top-1 "
            f"{test_metrics.top1_accuracy:.2%}. Artifacts: {run_dir}"
        )
        return run_dir
    except Exception as exc:
        failure = {
            "schema_version": 1,
            "attempt_id": attempt_id,
            "type": type(exc).__name__,
            "message": str(exc),
        }
        atomic_write_json(
            run_dir / "failure.json",
            failure,
        )
        if artifact_run_dir is not None:
            with suppress(OSError):
                sync_file_verified(
                    run_dir / "failure.json",
                    artifact_run_dir / "failure.json",
                    metadata={"attempt_id": attempt_id},
                )
        raise
