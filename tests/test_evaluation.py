import unittest
from dataclasses import replace

from vision_model_selector.evaluation import (
    evaluation_fingerprint,
    expected_calibration_error,
    mean_and_sample_std,
    normalize_transform_name,
    stochastic_eval_transforms,
    validate_evaluation_policy,
)
from vision_model_selector.schema import ConfigError, EvaluationPolicy


def safe_policy() -> EvaluationPolicy:
    return EvaluationPolicy(
        seed=4771,
        split_id="dataset:v1:test",
        deterministic=True,
        train_transforms=("RandomCrop(32, padding=4)", "RandomHorizontalFlip", "Normalize"),
        eval_transforms=("Resize(32)", "CenterCrop(32)", "Normalize"),
    )


class EvaluationTests(unittest.TestCase):
    def test_stochastic_eval_transform_guard(self) -> None:
        transforms = (
            "RandomCrop(32, padding=4)",
            "RandomHorizontalFlip",
            "ColorJitter(brightness=0.2)",
            "random_resized_crop",
            "MixUp",
        )
        for transform in transforms:
            with self.subTest(transform=transform):
                policy = replace(safe_policy(), eval_transforms=("Normalize", transform))
                with self.assertRaisesRegex(ConfigError, "stochastic transforms"):
                    validate_evaluation_policy(policy)

    def test_train_augmentation_is_allowed_but_eval_is_deterministic(self) -> None:
        policy = safe_policy()
        validate_evaluation_policy(policy)
        self.assertEqual(stochastic_eval_transforms(policy.eval_transforms), ())

    def test_deterministic_flag_is_required(self) -> None:
        with self.assertRaisesRegex(ConfigError, "deterministic must be true"):
            validate_evaluation_policy(replace(safe_policy(), deterministic=False))

    def test_fingerprint_is_stable_and_sensitive_to_eval_pipeline(self) -> None:
        policy = safe_policy()
        self.assertEqual(evaluation_fingerprint(policy), evaluation_fingerprint(policy))
        changed = replace(policy, eval_transforms=("Resize(40)", "CenterCrop(32)", "Normalize"))
        self.assertNotEqual(evaluation_fingerprint(policy), evaluation_fingerprint(changed))

    def test_transform_names_are_canonicalized(self) -> None:
        self.assertEqual(
            normalize_transform_name("RandomHorizontalFlip(p=0.5)"),
            "random_horizontal_flip_p_0_5",
        )

    def test_metric_helpers(self) -> None:
        mean, std = mean_and_sample_std([0.8, 0.9, 1.0])
        self.assertAlmostEqual(mean, 0.9)
        self.assertAlmostEqual(std, 0.1)
        self.assertAlmostEqual(expected_calibration_error([0.9, 0.6], [True, False], bins=2), 0.25)


if __name__ == "__main__":
    unittest.main()

