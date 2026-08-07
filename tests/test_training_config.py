import unittest
from pathlib import Path

from vision_model_selector.schema import Architecture, ConfigError
from vision_model_selector.training_config import (
    load_training_plan,
    pretrained_identity,
    training_plan_from_mapping,
)


ROOT = Path(__file__).resolve().parents[1]


def plan_mapping(*, dataset: str = "cifar100"):
    data = {"name": dataset, "root": "datasets"}
    if dataset == "synthetic":
        data.update(
            {
                "classes": 4,
                "image_size": 16,
                "channels": 3,
                "train_samples": 64,
                "validation_samples": 16,
                "test_samples": 16,
            }
        )
    return {
        "experiment": {
            "name": "training-test",
            "seeds": [11, 29, 47],
            "device": "cpu",
            "deterministic": True,
        },
        "data": data,
        "training": {
            "epochs": 10,
            "batch_size": 32,
            "learning_rate": 0.001,
        },
        "selection": {},
        "priorities": {
            "quality": 0.5,
            "robustness": 0.2,
            "calibration": 0.1,
            "latency": 0.1,
            "model_size": 0.1,
        },
        "models": [
            {"name": "cnn", "architecture": "cnn"},
            {"name": "vit", "architecture": "vit"},
        ],
    }


class TrainingConfigTests(unittest.TestCase):
    def test_checked_in_cifar100_training_plans_load(self) -> None:
        paths = sorted((ROOT / "configs" / "training").glob("cifar100_*.toml"))

        self.assertEqual(len(paths), 4)
        for path in paths:
            with self.subTest(path=path.name):
                plan = load_training_plan(path)
                self.assertEqual(plan.data.name, "cifar100")
                self.assertEqual(plan.data.classes, 100)

    def test_cifar100_uses_canonical_defaults(self) -> None:
        plan = training_plan_from_mapping(plan_mapping())

        self.assertEqual(plan.data.name, "cifar100")
        self.assertEqual(plan.data.classes, 100)
        self.assertEqual(plan.data.image_size, 32)
        self.assertEqual(plan.data.channels, 3)
        self.assertEqual(plan.data.train_samples, 45_000)
        self.assertEqual(plan.data.validation_samples, 5_000)
        self.assertEqual(plan.data.test_samples, 10_000)
        self.assertEqual(plan.data.split_seed, 4771)
        self.assertEqual(plan.data.active_train_samples, 45_000)

    def test_synthetic_smoke_mapping_remains_supported(self) -> None:
        plan = training_plan_from_mapping(plan_mapping(dataset="synthetic"))

        self.assertEqual(plan.data.name, "synthetic")
        self.assertEqual(plan.data.classes, 4)
        self.assertEqual(plan.data.train_samples, 64)

    def test_fraction_and_split_seed_are_parsed(self) -> None:
        mapping = plan_mapping()
        mapping["data"].update({"split_seed": 1234, "data_fraction": 0.1})

        plan = training_plan_from_mapping(mapping)

        self.assertEqual(plan.data.split_seed, 1234)
        self.assertEqual(plan.data.data_fraction, 0.1)
        self.assertEqual(plan.data.active_train_samples, 4_500)

    def test_fraction_must_retain_every_cifar100_class(self) -> None:
        mapping = plan_mapping()
        mapping["data"]["data_fraction"] = 0.001

        with self.assertRaisesRegex(ConfigError, "at least one training example"):
            training_plan_from_mapping(mapping)

    def test_cifar100_shape_and_capacity_are_fixed(self) -> None:
        wrong_shape = plan_mapping()
        wrong_shape["data"]["classes"] = 10
        with self.assertRaisesRegex(ConfigError, "classes=100"):
            training_plan_from_mapping(wrong_shape)

        oversized = plan_mapping()
        oversized["data"].update(
            {"train_samples": 49_000, "validation_samples": 5_000}
        )
        with self.assertRaisesRegex(ConfigError, "cannot exceed 50000"):
            training_plan_from_mapping(oversized)

    def test_training_and_supported_pretrained_model_fields_are_parsed(self) -> None:
        mapping = plan_mapping()
        mapping["training"].update(
            {
                "eval_batch_size": 64,
                "scheduler": "cosine",
                "warmup_epochs": 2,
                "checkpoint_every_epochs": 2,
                "checkpoint_keep_last": 3,
            }
        )
        mapping["models"][0].update(
            {
                "provider": "timm",
                "pretrained": True,
                "model_id": "resnet10t.c3_in1k",
                "freeze_backbone_epochs": 2,
                "input_size": 224,
            }
        )
        mapping["models"][1].update(
            {
                "provider": "timm",
                "pretrained": True,
                "model_id": "deit_tiny_patch16_224.fb_in1k",
                "freeze_backbone_epochs": 2,
                "input_size": 224,
                "patch_size": 16,
                "embed_dim": 192,
                "heads": 3,
            }
        )

        plan = training_plan_from_mapping(mapping)
        vit = next(model for model in plan.models if model.architecture is Architecture.VIT)

        self.assertEqual(plan.training.resolved_eval_batch_size, 64)
        self.assertEqual(plan.training.warmup_epochs, 2)
        self.assertEqual(plan.training.checkpoint_keep_last, 3)
        self.assertTrue(vit.pretrained)
        self.assertEqual(vit.provider, "timm")
        self.assertEqual(vit.input_size, 224)

    def test_unsupported_transfer_combinations_fail_during_validation(self) -> None:
        unsupported_provider = plan_mapping()
        unsupported_provider["models"][1]["provider"] = "torchvision"
        with self.assertRaisesRegex(ConfigError, "custom or timm"):
            training_plan_from_mapping(unsupported_provider)

        non_pretrained_timm = plan_mapping()
        non_pretrained_timm["models"][1].update(
            {"provider": "timm", "model_id": "deit_tiny_patch16_224.fb_in1k"}
        )
        with self.assertRaisesRegex(ConfigError, "pretrained=true"):
            training_plan_from_mapping(non_pretrained_timm)

        false_weight_label = plan_mapping()
        false_weight_label["models"][1].update(
            {
                "provider": "timm",
                "pretrained": True,
                "model_id": "deit_tiny_patch16_224.fb_in1k",
                "weights": "unverified-alias",
                "input_size": 224,
            }
        )
        with self.assertRaisesRegex(ConfigError, "weights overrides"):
            training_plan_from_mapping(false_weight_label)

    def test_eval_batch_size_defaults_to_training_batch_size(self) -> None:
        plan = training_plan_from_mapping(plan_mapping())

        self.assertEqual(plan.training.resolved_eval_batch_size, 32)

    def test_unknown_fields_are_rejected_instead_of_silently_defaulted(self) -> None:
        typo = plan_mapping()
        typo["data"]["data_faction"] = 0.1
        with self.assertRaisesRegex(ConfigError, r"unknown field.*data_faction"):
            training_plan_from_mapping(typo)

        model_typo = plan_mapping()
        model_typo["models"][0]["pretrainned"] = True
        with self.assertRaisesRegex(ConfigError, r"unknown field.*pretrainned"):
            training_plan_from_mapping(model_typo)

        extra_table = plan_mapping()
        extra_table["optimizer"] = {"name": "adamw"}
        with self.assertRaisesRegex(ConfigError, r"unknown field.*optimizer"):
            training_plan_from_mapping(extra_table)

    def test_configuration_types_are_not_coerced(self) -> None:
        string_epoch = plan_mapping()
        string_epoch["training"]["epochs"] = "10"
        with self.assertRaisesRegex(ConfigError, "training.epochs must be an integer"):
            training_plan_from_mapping(string_epoch)

        numeric_boolean = plan_mapping()
        numeric_boolean["training"]["amp"] = 1
        with self.assertRaisesRegex(ConfigError, "training.amp must be a boolean"):
            training_plan_from_mapping(numeric_boolean)

        boolean_seed = plan_mapping()
        boolean_seed["experiment"]["seeds"] = [True]
        with self.assertRaisesRegex(ConfigError, r"experiment.seeds\[0\] must be an integer"):
            training_plan_from_mapping(boolean_seed)

    def test_pretrained_identity_excludes_runtime_diagnostics(self) -> None:
        left = {
            "provider": "timm",
            "provider_version": "1.0.28",
            "model_id": "deit_tiny_patch16_224.fb_in1k",
            "source_state_sha256": "abc123",
            "source": "https://huggingface.co/timm/example",
            "license": "Apache-2.0",
            "pretraining_dataset": "ImageNet-1K",
            "feature_parity_max_abs_error": 0.000001,
        }
        right = left | {"feature_parity_max_abs_error": 0.000003}

        self.assertEqual(pretrained_identity(left), pretrained_identity(right))
        self.assertEqual(pretrained_identity(left)["license"], "Apache-2.0")
        self.assertNotIn("feature_parity_max_abs_error", pretrained_identity(left))


if __name__ == "__main__":
    unittest.main()
