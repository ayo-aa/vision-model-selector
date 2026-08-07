from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path

from vision_model_selector.config import load_experiment_config
from vision_model_selector.schema import ConfigError
from vision_model_selector.torch_artifacts import export_result_bundle, sha256_file
from vision_model_selector.training_aggregate import aggregate_runs
from vision_model_selector.training_config import load_training_plan


ROOT = Path(__file__).resolve().parents[1]


class TrainingAggregateTests(unittest.TestCase):
    def _write_run(
        self,
        root: Path,
        *,
        plan,
        model,
        model_index: int,
        seed: int,
        seed_index: int,
        hardware_name: str = "shared-test-gpu",
        attempt_id: str | None = None,
    ) -> Path:
        run_dir = root / model.name / f"seed-{seed}"
        run_dir.mkdir(parents=True)
        attempt = attempt_id or f"attempt-{model_index}-{seed_index}"
        model_input_size = model.input_size or plan.data.image_size
        train_transforms = [
            "random_crop_padding_4",
            "random_horizontal_flip",
            "normalize",
        ]
        eval_transforms = ["normalize"]
        if model.provider == "timm":
            transfer = [
                "cifar100_denormalize",
                f"bicubic_resize_{model_input_size}",
                "imagenet_normalize",
            ]
            train_transforms.extend(transfer)
            eval_transforms.extend(transfer)
        contract = {
            "source_image_size": 32,
            "model_input_size": model_input_size,
            "channels": 3,
            "train_transforms": train_transforms,
            "eval_transforms": eval_transforms,
        }
        provenance = (
            {"provider": "custom", "pretrained": False}
            if model.provider == "custom"
            else {
                "provider": "timm",
                "provider_version": "1.0.28",
                "pretrained": True,
                "model_id": model.model_id,
                "weights": "model-card-default",
                "implementation": f"test:{model.model_id}",
                "source_state_sha256": f"{model_index + 1:064x}",
                "custom_checkpoint_mapping": model.architecture.value == "vit",
                "source": f"https://huggingface.co/timm/{model.model_id}",
                "license": "Apache-2.0",
                "pretraining_dataset": "ImageNet-1K",
            }
        )
        payload = {
            "schema_version": 1,
            "attempt_id": attempt,
            "experiment": plan.experiment.name,
            "candidate": model.name,
            "architecture": model.architecture.value,
            "seed": seed,
            "config_fingerprint": plan.fingerprint,
            "model_signature": f"signature-{model.name}",
            "split_id": "fixed-cifar100-split",
            "evaluation_contract": contract,
            "pretrained": provenance,
            "best_epoch": 3,
            "evaluation_truncated": False,
            "training_truncated": False,
            "parameters": 950_000 + model_index,
            "training_flops_estimate": 1.0e12 + model_index,
            "latency": {
                "scope": "post_dataset_tensor_transfer_adapter_and_model_forward",
                "includes_model_input_resize": True,
                "excludes_dataset_decode_and_cpu_transforms": True,
                "batch_size": 1,
                "repeats": 50,
                "p50_ms": 2.0 + model_index,
                "p95_ms": 2.5 + model_index,
            },
            "test": {
                "top1_accuracy": 0.60 + model_index * 0.01 + seed_index * 0.001,
                "ece": 0.05,
            },
            "corruption": {"top1_accuracy": 0.40 + model_index * 0.01},
            "throughput": {
                "scope": "training-only",
                "examples": 45_000,
                "seconds": 90.0,
                "examples_per_second": 500.0,
            },
            "git_commit": "abc123",
            "hardware_fingerprint": {
                "torch": "test",
                "accelerator": {
                    "type": "cuda",
                    "name": hardware_name,
                    "cuda": "test",
                },
            },
        }
        manifest = {
            "schema_version": 1,
            "attempt_id": attempt,
            "experiment": plan.experiment.name,
            "candidate": model.name,
            "architecture": model.architecture.value,
            "seed": seed,
            "config_fingerprint": plan.fingerprint,
            "model_signature": f"signature-{model.name}",
            "split_id": "fixed-cifar100-split",
            "evaluation_contract": contract,
            "pretrained": provenance,
            "dataset": {
                "corruption": {
                    "name": "deterministic_gaussian_noise",
                    "severity_pixel_std": plan.data.corruption_severity,
                    "clamp": [0.0, 1.0],
                }
            },
            "git": {"commit": "abc123", "dirty": False},
        }
        progress = {
            "schema_version": 1,
            "attempt_id": attempt,
            "experiment": plan.experiment.name,
            "candidate": model.name,
            "seed": seed,
            "config_fingerprint": plan.fingerprint,
            "git_commit": "abc123",
        }
        completion = {
            "schema_version": 1,
            "attempt_id": attempt,
            "complete": True,
            "metrics": "metrics.json",
            "best_model": "best_model.pt",
            "best_epoch": 3,
        }
        for name, item in (
            ("metrics.json", payload),
            ("manifest.json", manifest),
            ("RUN_IN_PROGRESS.json", progress),
            ("RUN_COMPLETE.json", completion),
        ):
            (run_dir / name).write_text(json.dumps(item), encoding="utf-8")
        (run_dir / "best_model.pt").write_bytes(b"test-inference-weights")
        for artifact_name in (
            "metrics.json",
            "manifest.json",
            "RUN_IN_PROGRESS.json",
            "RUN_COMPLETE.json",
            "best_model.pt",
        ):
            artifact = run_dir / artifact_name
            (run_dir / f"{artifact_name}.ready.json").write_text(
                json.dumps(
                    {
                        "file": artifact_name,
                        "sha256": sha256_file(artifact),
                        "size_bytes": artifact.stat().st_size,
                        "attempt_id": attempt,
                        "git_commit": "abc123",
                        "config_fingerprint": plan.fingerprint,
                    }
                ),
                encoding="utf-8",
            )
        return run_dir

    def test_completed_seed_metrics_become_existing_selector_manifest(self) -> None:
        plan = load_training_plan(
            ROOT / "configs" / "training" / "cifar100_random_init.toml"
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            for model_index, model in enumerate(plan.models):
                for seed_index, seed in enumerate(plan.experiment.seeds):
                    self._write_run(
                        root,
                        plan=plan,
                        model=model,
                        model_index=model_index,
                        seed=seed,
                        seed_index=seed_index,
                    )

            output = root / "measured.toml"
            aggregate_runs(plan, runs_dir=root, output=output)
            measured = load_experiment_config(output)

            self.assertEqual(len(measured.candidates), 2)
            self.assertEqual(measured.task.image_height, 32)
            self.assertEqual(
                {candidate.name for candidate in measured.candidates},
                {model.name for model in plan.models},
            )
            summary = json.loads(
                output.with_suffix(".summary.json").read_text(encoding="utf-8")
            )
            self.assertTrue(summary["latency_comparable"])
            self.assertEqual(measured.task.augmentation_strength, 1.0)
            self.assertNotIn("augmentation_strength = 0.5", output.read_text())
            for candidate in summary["candidates"]:
                self.assertEqual(
                    candidate["pretrained"],
                    {"provider": "custom", "pretrained": False},
                )
                self.assertEqual(len(candidate["per_seed_metrics"]), 3)
                self.assertEqual(
                    [item["seed"] for item in candidate["per_seed_metrics"]],
                    sorted(plan.experiment.seeds),
                )
                self.assertIn("throughput", candidate["per_seed_metrics"][0])
                self.assertEqual(candidate["throughput_examples_per_second"], 500.0)

    def test_mixed_hardware_excludes_latency_but_keeps_quality_aggregate(self) -> None:
        plan = load_training_plan(
            ROOT / "configs" / "training" / "cifar100_random_init.toml"
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            for model_index, model in enumerate(plan.models):
                for seed_index, seed in enumerate(plan.experiment.seeds):
                    self._write_run(
                        root,
                        plan=plan,
                        model=model,
                        model_index=model_index,
                        seed=seed,
                        seed_index=seed_index,
                        hardware_name=f"gpu-{seed_index}",
                    )

            output = root / "mixed.toml"
            aggregate_runs(plan, runs_dir=root, output=output)
            measured = load_experiment_config(output)
            summary = json.loads(
                output.with_suffix(".summary.json").read_text(encoding="utf-8")
            )

            self.assertEqual(measured.priorities.latency, 0.0)
            self.assertAlmostEqual(sum(measured.priorities.as_dict().values()), 1.0)
            self.assertFalse(summary["latency_comparable"])

    def test_mixed_hardware_cannot_drop_a_hard_latency_constraint(self) -> None:
        base_plan = load_training_plan(
            ROOT / "configs" / "training" / "cifar100_random_init.toml"
        )
        plan = replace(
            base_plan,
            selection=replace(base_plan.selection, max_latency_ms=5.0),
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            for model_index, model in enumerate(plan.models):
                for seed_index, seed in enumerate(plan.experiment.seeds):
                    self._write_run(
                        root,
                        plan=plan,
                        model=model,
                        model_index=model_index,
                        seed=seed,
                        seed_index=seed_index,
                        hardware_name=f"gpu-{seed_index}",
                    )

            with self.assertRaisesRegex(ConfigError, "hard max_latency_ms"):
                aggregate_runs(plan, runs_dir=root, output=root / "invalid.toml")

    def test_transfer_aggregate_records_224_imagenet_preprocessing(self) -> None:
        plan = load_training_plan(
            ROOT / "configs" / "training" / "cifar100_pretrained.toml"
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            for model_index, model in enumerate(plan.models):
                for seed_index, seed in enumerate(plan.experiment.seeds):
                    self._write_run(
                        root,
                        plan=plan,
                        model=model,
                        model_index=model_index,
                        seed=seed,
                        seed_index=seed_index,
                    )

            output = root / "transfer.toml"
            aggregate_runs(plan, runs_dir=root, output=output)
            measured = load_experiment_config(output)

            self.assertEqual(measured.task.image_height, 224)
            self.assertIn("bicubic_resize_224", measured.evaluation.eval_transforms)
            self.assertIn("imagenet_normalize", measured.evaluation.eval_transforms)
            summary = json.loads(
                output.with_suffix(".summary.json").read_text(encoding="utf-8")
            )
            for candidate in summary["candidates"]:
                self.assertEqual(candidate["pretrained"]["provider"], "timm")
                self.assertEqual(candidate["pretrained"]["provider_version"], "1.0.28")
                self.assertIn("source_state_sha256", candidate["pretrained"])
                self.assertEqual(candidate["pretrained"]["license"], "Apache-2.0")
                self.assertIn("source", candidate["pretrained"])

    def test_max_train_batches_plan_cannot_be_published(self) -> None:
        base_plan = load_training_plan(
            ROOT / "configs" / "training" / "cifar100_random_init.toml"
        )
        plan = replace(
            base_plan,
            training=replace(base_plan.training, max_train_batches=1),
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            for model_index, model in enumerate(plan.models):
                for seed_index, seed in enumerate(plan.experiment.seeds):
                    self._write_run(
                        root,
                        plan=plan,
                        model=model,
                        model_index=model_index,
                        seed=seed,
                        seed_index=seed_index,
                    )

            with self.assertRaisesRegex(ConfigError, "truncated smoke metrics"):
                aggregate_runs(plan, runs_dir=root, output=root / "invalid.toml")

    def test_manifest_and_metrics_pretrained_provenance_must_match(self) -> None:
        plan = load_training_plan(
            ROOT / "configs" / "training" / "cifar100_random_init.toml"
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            run_dir = self._write_run(
                root,
                plan=plan,
                model=plan.models[0],
                model_index=0,
                seed=plan.experiment.seeds[0],
                seed_index=0,
            )
            manifest_path = run_dir / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["pretrained"] = {"provider": "custom", "pretrained": True}
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            with self.assertRaisesRegex(ConfigError, "pretrained provenance"):
                aggregate_runs(plan, runs_dir=root, output=root / "invalid.toml")

    def test_export_validates_attempt_and_never_packages_failure_marker(self) -> None:
        plan = load_training_plan(
            ROOT / "configs" / "training" / "cifar100_random_init.toml"
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            run_dir = self._write_run(
                root,
                plan=plan,
                model=plan.models[0],
                model_index=0,
                seed=plan.experiment.seeds[0],
                seed_index=0,
            )
            (run_dir / "failure.json").write_text(
                json.dumps({"attempt_id": "older-attempt", "message": "old failure"}),
                encoding="utf-8",
            )
            output = root / "result.zip"
            export_result_bundle(run_dir, output)
            with zipfile.ZipFile(output) as archive:
                self.assertNotIn("failure.json", archive.namelist())
                self.assertIn("RUN_COMPLETE.json", archive.namelist())

            attempt = json.loads((run_dir / "metrics.json").read_text())["attempt_id"]
            (run_dir / "failure.json").write_text(
                json.dumps({"attempt_id": attempt, "message": "same attempt failed"}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ConfigError, "also records a failure"):
                export_result_bundle(run_dir, root / "must-not-exist.zip")

    def test_export_rejects_dirty_git_and_corrupt_readiness(self) -> None:
        plan = load_training_plan(
            ROOT / "configs" / "training" / "cifar100_random_init.toml"
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            run_dir = self._write_run(
                root,
                plan=plan,
                model=plan.models[0],
                model_index=0,
                seed=plan.experiment.seeds[0],
                seed_index=0,
            )
            manifest_path = run_dir / "manifest.json"
            original_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            dirty_manifest = dict(original_manifest)
            dirty_manifest["git"] = {"commit": "abc123", "dirty": True}
            manifest_path.write_text(json.dumps(dirty_manifest), encoding="utf-8")
            with self.assertRaisesRegex(ConfigError, "clean Git checkout"):
                export_result_bundle(run_dir, root / "dirty.zip")

            manifest_path.write_text(json.dumps(original_manifest), encoding="utf-8")
            metrics_path = run_dir / "metrics.json"
            (run_dir / "metrics.json.ready.json").write_text(
                json.dumps(
                    {
                        "file": "metrics.json",
                        "size_bytes": metrics_path.stat().st_size,
                        "sha256": "not-the-real-checksum",
                        "attempt_id": original_manifest["attempt_id"],
                    }
                ),
                encoding="utf-8",
            )
            self.assertNotEqual(sha256_file(metrics_path), "not-the-real-checksum")
            with self.assertRaisesRegex(ConfigError, "readiness verification failed"):
                export_result_bundle(run_dir, root / "corrupt.zip")

    def test_stale_completion_from_an_old_attempt_is_rejected(self) -> None:
        plan = load_training_plan(
            ROOT / "configs" / "training" / "cifar100_random_init.toml"
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            model = plan.models[0]
            run_dir = self._write_run(
                root,
                plan=plan,
                model=model,
                model_index=0,
                seed=plan.experiment.seeds[0],
                seed_index=0,
            )
            marker = json.loads((run_dir / "RUN_IN_PROGRESS.json").read_text())
            marker["attempt_id"] = "new-failed-attempt"
            (run_dir / "RUN_IN_PROGRESS.json").write_text(json.dumps(marker))

            with self.assertRaisesRegex(ConfigError, "one completed attempt"):
                aggregate_runs(plan, runs_dir=root, output=root / "invalid.toml")


if __name__ == "__main__":
    unittest.main()
