import importlib.metadata
import importlib.util
import os
import unittest
from pathlib import Path


TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None
TIMM_AVAILABLE = importlib.util.find_spec("timm") is not None
NETWORK_TESTS = os.environ.get("VISION_MODEL_SELECTOR_NETWORK_TESTS") == "1"
ROOT = Path(__file__).resolve().parents[1]

if TORCH_AVAILABLE:
    import torch
    from torch import nn

    from vision_model_selector.schema import Architecture
    from vision_model_selector.torch_models import CompactVisionTransformer
    from vision_model_selector.torch_pretrained import (
        DeterministicGlobalAveragePool,
        _custom_deit_from_timm,
        build_pretrained_model,
        build_transfer_architecture_for_budget,
    )
    from vision_model_selector.training_config import ModelTrainingPlan, load_training_plan


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch optional dependency is not installed")
class TorchPretrainedTests(unittest.TestCase):
    def test_timm_style_weights_map_into_custom_attention_stack(self) -> None:
        reference = CompactVisionTransformer(
            channels=3,
            classes=10,
            image_size=16,
            patch_size=4,
            embed_dim=16,
            depth=1,
            heads=4,
            mlp_ratio=2.0,
            dropout=0.0,
        )

        class FakeSource(nn.Module):
            def __init__(self, model):
                super().__init__()
                self.model = model

            def state_dict(self, *args, **kwargs):
                renamed = {}
                for name, value in self.model.state_dict().items():
                    source_name = name
                    source_name = source_name.replace("patch_embedding.", "patch_embed.proj.")
                    source_name = source_name.replace("class_token", "cls_token")
                    source_name = source_name.replace("position_embedding", "pos_embed")
                    source_name = source_name.replace("encoder.", "blocks.")
                    source_name = source_name.replace("classifier.", "head.")
                    renamed[source_name] = value
                return renamed

            def forward_features(self, inputs):
                return self.model.forward_features(inputs)

        plan = ModelTrainingPlan(
            name="fake-deit",
            architecture=Architecture.VIT,
            provider="timm",
            pretrained=True,
            model_id="fake",
            input_size=16,
            patch_size=4,
            embed_dim=16,
            depth=1,
            heads=4,
            mlp_ratio=2.0,
        )
        mapped, provenance = _custom_deit_from_timm(
            FakeSource(reference),
            plan,
            channels=3,
            classes=10,
        )

        self.assertEqual(provenance["mapping_coverage"], 1.0)
        self.assertLessEqual(provenance["feature_parity_max_abs_error"], 1e-7)
        sample = torch.randn(2, 3, 16, 16)
        torch.testing.assert_close(
            mapped.forward_features(sample),
            reference.forward_features(sample),
        )


@unittest.skipUnless(
    TORCH_AVAILABLE and TIMM_AVAILABLE,
    "PyTorch and the exactly pinned timm dependency are required",
)
class PinnedArchitectureTests(unittest.TestCase):
    def test_exact_timm_architectures_and_real_deit_keys_are_compatible(self) -> None:
        self.assertEqual(importlib.metadata.version("timm"), "1.0.28")
        plan = load_training_plan(ROOT / "configs" / "training" / "cifar100_pretrained.toml")
        models = {candidate.architecture: candidate for candidate in plan.models}

        cnn = build_transfer_architecture_for_budget(
            models[Architecture.CNN],
            channels=3,
            classes=100,
        )
        self.assertIsInstance(cnn.global_pool, DeterministicGlobalAveragePool)
        with torch.no_grad():
            self.assertEqual(tuple(cnn(torch.zeros(1, 3, 224, 224)).shape), (1, 100))

        vit = build_transfer_architecture_for_budget(
            models[Architecture.VIT],
            channels=3,
            classes=100,
        )
        self.assertIsInstance(vit, CompactVisionTransformer)
        with torch.no_grad():
            self.assertEqual(tuple(vit(torch.zeros(1, 3, 224, 224)).shape), (1, 100))


@unittest.skipUnless(
    TORCH_AVAILABLE and TIMM_AVAILABLE and NETWORK_TESTS,
    "set VISION_MODEL_SELECTOR_NETWORK_TESTS=1 to download public checkpoints",
)
class PinnedCheckpointNetworkTests(unittest.TestCase):
    def test_pinned_public_weights_and_deit_feature_parity(self) -> None:
        expected_digests = {
            "resnet10t.c3_in1k": (
                "d7f0448bd1f65969e0c8c490dfc444101524e0c30469a4b156534ed77d75e739"
            ),
            "deit_tiny_patch16_224.fb_in1k": (
                "2f4ccb35d484075cf3e1197bcf34e4966998552c260e153c94bbd321c7ee3e6f"
            ),
        }
        plan = load_training_plan(ROOT / "configs" / "training" / "cifar100_pretrained.toml")
        for candidate in plan.models:
            with self.subTest(model_id=candidate.model_id):
                bundle = build_pretrained_model(candidate, channels=3, classes=100)
                self.assertEqual(
                    bundle.provenance["source_state_sha256"],
                    expected_digests[candidate.model_id],
                )
                if candidate.architecture is Architecture.VIT:
                    self.assertEqual(bundle.provenance["mapping_coverage"], 1.0)
                    self.assertLessEqual(
                        bundle.provenance["feature_parity_max_abs_error"],
                        1e-5,
                    )


if __name__ == "__main__":
    unittest.main()
