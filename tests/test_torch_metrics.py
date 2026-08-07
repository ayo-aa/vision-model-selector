import importlib.util
import unittest


TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None

if TORCH_AVAILABLE:
    import torch

    from vision_model_selector.schema import ConfigError
    from vision_model_selector.torch_metrics import classification_metrics


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch optional dependency is not installed")
class TorchMetricTests(unittest.TestCase):
    def test_accuracy_calibration_brier_and_coarse_metrics(self) -> None:
        logits = torch.tensor(
            [
                [5.0, 1.0, 0.0],
                [1.0, 4.0, 0.0],
                [0.0, 4.0, 1.0],
                [0.0, 1.0, 5.0],
                [0.0, 1.0, 4.0],
                [0.0, 4.0, 1.0],
            ]
        )
        targets = torch.tensor([0, 0, 1, 2, 2, 1])

        result = classification_metrics(
            logits,
            targets,
            bins=5,
            coarse_mapping=[0, 0, 1],
        )

        self.assertEqual(result.examples, 6)
        self.assertAlmostEqual(result.top1_accuracy, 5 / 6)
        self.assertEqual(result.top5_accuracy, 1.0)
        self.assertEqual(result.coarse_accuracy, 1.0)
        self.assertGreaterEqual(result.ece, 0.0)
        self.assertGreaterEqual(result.brier_score, 0.0)
        self.assertAlmostEqual(result.worst_class_accuracy, 0.5)

    def test_invalid_metric_shapes_fail(self) -> None:
        with self.assertRaisesRegex(ConfigError, "logits"):
            classification_metrics(torch.ones(2, 3, 1), torch.zeros(2, dtype=torch.long))

    def test_nonfinite_logits_and_invalid_bins_fail(self) -> None:
        targets = torch.tensor([0, 1])
        with self.assertRaisesRegex(ConfigError, "finite"):
            classification_metrics(
                torch.tensor([[float("nan"), 0.0], [0.0, 1.0]]),
                targets,
            )
        with self.assertRaisesRegex(ConfigError, "positive integer"):
            classification_metrics(torch.ones(2, 2), targets, bins=True)

    def test_unobserved_classes_are_not_counted_as_failures(self) -> None:
        result = classification_metrics(
            torch.tensor([[4.0, 0.0, 0.0], [0.0, 4.0, 0.0]]),
            torch.tensor([0, 1]),
        )

        self.assertIsNone(result.per_class_accuracy["2"])
        self.assertEqual(result.worst_class_accuracy, 1.0)


if __name__ == "__main__":
    unittest.main()
