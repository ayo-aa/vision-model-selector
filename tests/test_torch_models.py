import unittest

try:
    import torch
except ImportError:  # pragma: no cover - permits the documented core-only install
    torch = None

if torch is not None:
    from vision_model_selector.schema import Architecture, ConfigError
    from vision_model_selector.torch_models import (
        CompactVisionTransformer,
        MultiHeadSelfAttention,
        PreNormTransformerBlock,
        ResidualCNN,
        build_torch_model,
        count_trainable_parameters,
    )
    from vision_model_selector.training_config import ModelTrainingPlan


def matched_plans():
    cnn = ModelTrainingPlan(
        name="matched-cnn",
        architecture=Architecture.CNN,
        widths=(24, 48, 96, 192),
        blocks=(1, 3, 2, 1),
    )
    vit = ModelTrainingPlan(
        name="matched-vit",
        architecture=Architecture.VIT,
        patch_size=4,
        embed_dim=128,
        depth=7,
        heads=4,
        mlp_ratio=2.0,
        dropout=0.0,
    )
    return cnn, vit


@unittest.skipIf(torch is None, "PyTorch training dependencies are not installed")
class TorchModelTests(unittest.TestCase):
    def test_matched_models_produce_class_logits(self) -> None:
        cnn_plan, vit_plan = matched_plans()
        inputs = torch.randn(2, 3, 32, 32)

        cnn = build_torch_model(cnn_plan, channels=3, classes=100, image_size=32)
        vit = build_torch_model(vit_plan, channels=3, classes=100, image_size=32)

        self.assertEqual(tuple(cnn(inputs).shape), (2, 100))
        self.assertEqual(tuple(vit(inputs).shape), (2, 100))

        features = vit.forward_features(inputs)
        self.assertEqual(tuple(features.shape), (2, 128))
        torch.testing.assert_close(vit(inputs), vit.classifier(features))

    def test_exact_matched_parameter_counts(self) -> None:
        cnn_plan, vit_plan = matched_plans()
        cnn = build_torch_model(cnn_plan, channels=3, classes=100, image_size=32)
        vit = build_torch_model(vit_plan, channels=3, classes=100, image_size=32)

        self.assertEqual(count_trainable_parameters(cnn), 959_452)
        self.assertEqual(count_trainable_parameters(vit), 955_236)

    def test_transformer_state_dict_exposes_explicit_attention_and_mlp(self) -> None:
        _, vit_plan = matched_plans()
        vit = build_torch_model(vit_plan, channels=3, classes=100, image_size=32)
        parameter_names = set(vit.state_dict())

        self.assertIn("encoder.0.attn.qkv.weight", parameter_names)
        self.assertIn("encoder.0.attn.proj.weight", parameter_names)
        self.assertIn("encoder.0.mlp.fc1.weight", parameter_names)
        self.assertIn("encoder.0.mlp.fc2.weight", parameter_names)

    def test_attention_probabilities_and_gradients(self) -> None:
        torch.manual_seed(7)
        attention = MultiHeadSelfAttention(embed_dim=32, heads=4, dropout=0.0)
        inputs = torch.randn(2, 5, 32, requires_grad=True)

        output, probabilities = attention(inputs, return_attention=True)

        self.assertEqual(tuple(output.shape), (2, 5, 32))
        self.assertEqual(tuple(probabilities.shape), (2, 4, 5, 5))
        torch.testing.assert_close(
            probabilities.sum(dim=-1),
            torch.ones(2, 4, 5),
            rtol=1e-6,
            atol=1e-6,
        )
        self.assertTrue(torch.all(probabilities >= 0.0).item())
        self.assertTrue(torch.all(probabilities <= 1.0).item())

        output.square().mean().backward()
        self.assertIsNotNone(inputs.grad)
        self.assertIsNotNone(attention.qkv.weight.grad)
        self.assertTrue(torch.isfinite(inputs.grad).all().item())
        self.assertGreater(attention.qkv.weight.grad.abs().sum().item(), 0.0)

    def test_attention_initialization_and_forward_are_deterministic(self) -> None:
        inputs = torch.linspace(-1.0, 1.0, steps=2 * 6 * 32).reshape(2, 6, 32)
        torch.manual_seed(4771)
        first = MultiHeadSelfAttention(embed_dim=32, heads=4, dropout=0.0)
        torch.manual_seed(4771)
        second = MultiHeadSelfAttention(embed_dim=32, heads=4, dropout=0.0)

        first_output, first_probabilities = first(inputs, return_attention=True)
        second_output, second_probabilities = second(inputs, return_attention=True)

        torch.testing.assert_close(first_output, second_output, rtol=0.0, atol=0.0)
        torch.testing.assert_close(
            first_probabilities,
            second_probabilities,
            rtol=0.0,
            atol=0.0,
        )

    def test_pre_norm_block_returns_attention_without_changing_shape(self) -> None:
        block = PreNormTransformerBlock(
            embed_dim=32,
            heads=4,
            mlp_ratio=2.0,
            dropout=0.0,
        )
        output, probabilities = block(
            torch.randn(3, 9, 32),
            return_attention=True,
        )

        self.assertEqual(tuple(output.shape), (3, 9, 32))
        self.assertEqual(tuple(probabilities.shape), (3, 4, 9, 9))

    def test_invalid_model_and_attention_configurations_fail_early(self) -> None:
        with self.assertRaisesRegex(ConfigError, "widths and blocks"):
            ResidualCNN(channels=3, classes=100, widths=(24, 48), blocks=(1,))
        with self.assertRaisesRegex(ConfigError, "widths must be positive"):
            ResidualCNN(channels=3, classes=100, widths=(24, 0), blocks=(1, 1))
        with self.assertRaisesRegex(ConfigError, "divisible by heads"):
            MultiHeadSelfAttention(embed_dim=30, heads=4)
        with self.assertRaisesRegex(ConfigError, "image_size must be divisible"):
            CompactVisionTransformer(
                channels=3,
                classes=100,
                image_size=32,
                patch_size=6,
                embed_dim=128,
                depth=2,
                heads=4,
                mlp_ratio=2.0,
                dropout=0.0,
            )

    def test_vit_rejects_incompatible_input_shape(self) -> None:
        _, vit_plan = matched_plans()
        vit = build_torch_model(vit_plan, channels=3, classes=100, image_size=32)

        with self.assertRaisesRegex(ValueError, "expected 3 input channels"):
            vit(torch.randn(1, 1, 32, 32))
        with self.assertRaisesRegex(ValueError, "expected 32x32"):
            vit(torch.randn(1, 3, 28, 32))


if __name__ == "__main__":
    unittest.main()
