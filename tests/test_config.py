import unittest
from pathlib import Path

from vision_model_selector.config import experiment_config_from_mapping, load_experiment_config
from vision_model_selector.schema import Architecture, ConfigError


ROOT = Path(__file__).resolve().parents[1]


class ConfigTests(unittest.TestCase):
    def test_checked_in_config_loads(self) -> None:
        config = load_experiment_config(ROOT / "configs" / "cifar10_matched.toml")

        self.assertEqual(config.project.name, "cifar10-matched-budget-example")
        self.assertEqual(len(config.candidates), 2)
        self.assertEqual(
            {candidate.architecture for candidate in config.candidates},
            {Architecture.CNN, Architecture.VIT},
        )
        self.assertEqual(config.task.examples_per_class, 4500)

    def test_missing_table_has_actionable_error(self) -> None:
        with self.assertRaisesRegex(ConfigError, r"\[task\]"):
            experiment_config_from_mapping({"project": {"name": "incomplete"}})

    def test_priority_weights_must_sum_to_one(self) -> None:
        data = {
            "project": {"name": "bad-weights"},
            "task": {
                "training_examples": 100,
                "classes": 2,
                "image_height": 8,
                "image_width": 8,
                "channels": 1,
            },
            "priorities": {
                "quality": 0.5,
                "robustness": 0.5,
                "calibration": 0.5,
                "latency": 0.0,
                "model_size": 0.0,
            },
            "evaluation": {
                "seed": 1,
                "split_id": "fixed",
                "deterministic": True,
            },
            "candidates": [],
        }
        with self.assertRaisesRegex(ConfigError, "sum to 1.0"):
            experiment_config_from_mapping(data)


if __name__ == "__main__":
    unittest.main()

