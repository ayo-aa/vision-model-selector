import importlib.util
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock


TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None
ROOT = Path(__file__).resolve().parents[1]

if TORCH_AVAILABLE:
    import torch

    import vision_model_selector.torch_training as training_module
    from vision_model_selector.torch_checkpoint import newest_verified_checkpoint
    from vision_model_selector.torch_training import _classification_loss, run_training
    from vision_model_selector.training_config import load_training_plan


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch optional dependency is not installed")
class TorchTrainingTests(unittest.TestCase):
    def test_synthetic_training_writes_resumable_complete_run(self) -> None:
        plan = load_training_plan(ROOT / "configs" / "training" / "synthetic_smoke.toml")
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            messages: list[str] = []
            run_dir = run_training(
                plan,
                candidate_name="smoke-residual-cnn",
                seed=11,
                output_dir=root / "local",
                artifact_dir=root / "artifacts",
                device_override="cpu",
                resume="none",
                progress=messages.append,
            )

            self.assertTrue((run_dir / "RUN_COMPLETE.json").is_file())
            self.assertTrue((run_dir / "RUN_IN_PROGRESS.json").is_file())
            self.assertTrue((run_dir / "best_model.pt").is_file())
            metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics["optimizer_steps"], 2)
            self.assertEqual(metrics["candidate"], "smoke-residual-cnn")
            self.assertTrue(metrics["training_truncated"])
            self.assertGreater(metrics["throughput"]["examples_per_second"], 0.0)
            self.assertEqual(
                metrics["throughput"]["examples"],
                metrics["examples_seen"],
            )
            self.assertAlmostEqual(
                metrics["throughput"]["examples_per_second"],
                metrics["throughput"]["examples"]
                / metrics["throughput"]["seconds"],
            )
            self.assertIn("Evaluating the clean test set...", messages)
            self.assertIn(
                "Evaluating the configured corrupted-image test set...",
                messages,
            )
            self.assertIn("Measuring inference latency...", messages)
            artifact_run = (
                root
                / "artifacts"
                / plan.experiment.name
                / "smoke-residual-cnn"
                / "seed-11"
            )
            self.assertIsNotNone(newest_verified_checkpoint(artifact_run))

            resumed = run_training(
                plan,
                candidate_name="smoke-residual-cnn",
                seed=11,
                output_dir=root / "fresh-local",
                artifact_dir=root / "artifacts",
                device_override="cpu",
                resume="auto",
            )
            resumed_history = json.loads(
                (resumed / "history.json").read_text(encoding="utf-8")
            )
            self.assertEqual(len(resumed_history), 1)

    def test_corrupt_local_auto_resume_falls_back_to_verified_artifact(self) -> None:
        plan = load_training_plan(ROOT / "configs" / "training" / "synthetic_smoke.toml")
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            local = root / "local"
            artifacts = root / "artifacts"
            first = run_training(
                plan,
                candidate_name="smoke-residual-cnn",
                seed=11,
                output_dir=local,
                artifact_dir=artifacts,
                device_override="cpu",
                resume="none",
            )
            (first / "checkpoint-latest.pt").write_bytes(b"not-a-checkpoint")
            messages: list[str] = []

            resumed = run_training(
                plan,
                candidate_name="smoke-residual-cnn",
                seed=11,
                output_dir=local,
                artifact_dir=artifacts,
                device_override="cpu",
                resume="auto",
                progress=messages.append,
            )

            self.assertTrue((resumed / "RUN_COMPLETE.json").is_file())
            self.assertTrue(any("Ignoring unusable" in message for message in messages))

    def test_fresh_run_clears_prior_remote_checkpoint_lineage(self) -> None:
        base_plan = load_training_plan(ROOT / "configs" / "training" / "synthetic_smoke.toml")
        plan = replace(base_plan, training=replace(base_plan.training, epochs=2))
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            artifacts = root / "artifacts"
            run_training(
                plan,
                candidate_name="smoke-residual-cnn",
                seed=11,
                output_dir=root / "first-local",
                artifact_dir=artifacts,
                device_override="cpu",
                resume="none",
            )
            artifact_run = (
                artifacts
                / plan.experiment.name
                / "smoke-residual-cnn"
                / "seed-11"
            )
            self.assertEqual(
                newest_verified_checkpoint(artifact_run).name,
                "checkpoint-epoch-0001.pt",
            )

            real_train_epoch = training_module._train_epoch
            calls = 0

            def stop_before_second_epoch(*args: object, **kwargs: object):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise RuntimeError("simulated runtime interruption")
                return real_train_epoch(*args, **kwargs)

            with mock.patch.object(
                training_module,
                "_train_epoch",
                side_effect=stop_before_second_epoch,
            ):
                with self.assertRaisesRegex(RuntimeError, "simulated runtime interruption"):
                    run_training(
                        plan,
                        candidate_name="smoke-residual-cnn",
                        seed=11,
                        output_dir=root / "second-local",
                        artifact_dir=artifacts,
                        device_override="cpu",
                        resume="none",
                    )

            newest = newest_verified_checkpoint(artifact_run)
            self.assertIsNotNone(newest)
            self.assertEqual(newest.name, "checkpoint-epoch-0000.pt")
            self.assertFalse((artifact_run / "checkpoint-epoch-0001.pt").exists())

            resumed = run_training(
                plan,
                candidate_name="smoke-residual-cnn",
                seed=11,
                output_dir=root / "third-local",
                artifact_dir=artifacts,
                device_override="cpu",
                resume="auto",
            )
            resumed_history = json.loads(
                (resumed / "history.json").read_text(encoding="utf-8")
            )
            self.assertEqual([row["epoch"] for row in resumed_history], [0, 1])

    def test_failed_rerun_invalidates_old_publishable_local_outputs(self) -> None:
        plan = load_training_plan(ROOT / "configs" / "training" / "synthetic_smoke.toml")
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            run_dir = run_training(
                plan,
                candidate_name="smoke-residual-cnn",
                seed=11,
                output_dir=root,
                device_override="cpu",
                resume="none",
            )
            self.assertTrue((run_dir / "metrics.json").exists())

            with mock.patch(
                "vision_model_selector.torch_training.build_dataset_bundle",
                side_effect=RuntimeError("simulated data failure"),
            ):
                with self.assertRaisesRegex(RuntimeError, "simulated data failure"):
                    run_training(
                        plan,
                        candidate_name="smoke-residual-cnn",
                        seed=11,
                        output_dir=root,
                        device_override="cpu",
                        resume="none",
                    )

            self.assertFalse((run_dir / "RUN_COMPLETE.json").exists())
            self.assertFalse((run_dir / "metrics.json").exists())
            self.assertTrue((run_dir / "failure.json").exists())

    def test_explicit_missing_resume_path_fails(self) -> None:
        plan = load_training_plan(ROOT / "configs" / "training" / "synthetic_smoke.toml")
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            with self.assertRaisesRegex(Exception, "explicit resume checkpoint was not found"):
                run_training(
                    plan,
                    candidate_name="smoke-residual-cnn",
                    seed=11,
                    output_dir=root,
                    device_override="cpu",
                    resume=str(root / "missing.pt"),
                )

    def test_deterministic_loss_matches_cross_entropy(self) -> None:
        logits = torch.randn(7, 4, requires_grad=True)
        targets = torch.tensor([0, 1, 2, 3, 0, 1, 2])

        actual = _classification_loss(logits, targets)
        expected = torch.nn.functional.cross_entropy(logits, targets)

        torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
