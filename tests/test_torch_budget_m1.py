import contextlib
import io
import importlib.util
import unittest
from pathlib import Path


TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None
TIMM_AVAILABLE = importlib.util.find_spec("timm") is not None
ROOT = Path(__file__).resolve().parents[1]

if TORCH_AVAILABLE:
    from vision_model_selector.cli import main
    from vision_model_selector.torch_budget import estimate_forward_macs
    from vision_model_selector.torch_models import build_torch_model
    from vision_model_selector.training_config import load_training_plan


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch optional dependency is not installed")
class TorchBudgetM1Tests(unittest.TestCase):
    def test_checked_in_scratch_pair_matches_parameters_and_macs(self) -> None:
        plan = load_training_plan(ROOT / "configs" / "training" / "cifar100_random_init.toml")
        budgets = {}
        for candidate in plan.models:
            model = build_torch_model(
                candidate,
                channels=plan.data.channels,
                classes=plan.data.classes,
                image_size=plan.data.image_size,
            )
            budgets[candidate.name] = estimate_forward_macs(
                model,
                channels=plan.data.channels,
                image_size=plan.data.image_size,
            )

        cnn = budgets["scratch-residual-cnn"]
        vit = budgets["scratch-compact-vit"]
        self.assertEqual(cnn.parameters, 959_452)
        self.assertEqual(vit.parameters, 955_236)
        self.assertEqual(cnn.forward_macs, 67_922_688)
        self.assertEqual(vit.forward_macs, 67_614_976)
        self.assertLess(abs(cnn.parameters - vit.parameters) / cnn.parameters, 0.005)
        self.assertLess(abs(cnn.forward_macs - vit.forward_macs) / cnn.forward_macs, 0.005)

    @unittest.skipUnless(TIMM_AVAILABLE, "the exactly pinned timm dependency is required")
    def test_transfer_budget_cli_uses_supported_timm_architectures_offline(self) -> None:
        config = ROOT / "configs" / "training" / "cifar100_pretrained.toml"
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            exit_code = main(["training", "budget", "--config", str(config)])

        self.assertEqual(exit_code, 0)
        rendered = stdout.getvalue()
        self.assertIn("pretrained-resnet10t: parameters=4,973,788", rendered)
        self.assertIn("pretrained-deit-tiny: parameters=5,543,716", rendered)
        self.assertIn("Parameter gap: 10.28% (matched)", rendered)


if __name__ == "__main__":
    unittest.main()
