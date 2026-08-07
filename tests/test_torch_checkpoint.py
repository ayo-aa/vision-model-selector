import importlib.util
import tempfile
import unittest
from pathlib import Path


TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None

if TORCH_AVAILABLE:
    import torch

    from vision_model_selector.schema import ConfigError
    from vision_model_selector.torch_checkpoint import (
        load_checkpoint,
        newest_verified_checkpoint,
        prune_verified_checkpoints,
        save_checkpoint,
        sync_checkpoint,
        validate_checkpoint,
    )


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch optional dependency is not installed")
class TorchCheckpointTests(unittest.TestCase):
    def test_versioned_checkpoint_is_verified_and_discoverable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            local = root / "local.pt"
            payload = {
                "schema_version": 1,
                "epoch": 2,
                "git_commit": "abc",
                "config_fingerprint": "config",
                "model_signature": "model",
                "split_id": "split",
                "tensor": torch.arange(4),
            }
            save_checkpoint(local, payload)
            destination = sync_checkpoint(
                local,
                root / "artifacts",
                epoch=2,
                metadata={
                    "git_commit": "abc",
                    "config_fingerprint": "config",
                    "model_signature": "model",
                    "split_id": "split",
                },
            )

            self.assertEqual(newest_verified_checkpoint(root / "artifacts"), destination)
            loaded = load_checkpoint(destination)
            validate_checkpoint(
                loaded,
                git_commit="abc",
                config_fingerprint="config",
                model_signature="model",
                split_id="split",
            )
            with self.assertRaisesRegex(ConfigError, "incompatible"):
                validate_checkpoint(
                    loaded,
                    git_commit="different",
                    config_fingerprint="config",
                    model_signature="model",
                    split_id="split",
                )

    def test_retention_keeps_only_newest_verified_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            local = root / "local.pt"
            artifact = root / "artifacts"
            for epoch in range(4):
                save_checkpoint(local, {"schema_version": 1, "epoch": epoch})
                sync_checkpoint(local, artifact, epoch=epoch, metadata={})

            removed = prune_verified_checkpoints(artifact, keep_last=2)

            self.assertEqual(len(removed), 4)
            self.assertEqual(newest_verified_checkpoint(artifact).name, "checkpoint-epoch-0003.pt")
            self.assertFalse((artifact / "checkpoint-epoch-0000.pt").exists())
            self.assertTrue((artifact / "checkpoint-epoch-0002.pt").exists())

    def test_force_only_bypasses_git_mismatch(self) -> None:
        payload = {
            "git_commit": "old",
            "config_fingerprint": "config",
            "model_signature": "model",
            "split_id": "split",
        }
        validate_checkpoint(
            payload,
            git_commit="new",
            config_fingerprint="config",
            model_signature="model",
            split_id="split",
            force=True,
        )
        with self.assertRaisesRegex(ConfigError, "structurally incompatible"):
            validate_checkpoint(
                payload,
                git_commit="new",
                config_fingerprint="changed",
                model_signature="model",
                split_id="split",
                force=True,
            )


if __name__ == "__main__":
    unittest.main()
