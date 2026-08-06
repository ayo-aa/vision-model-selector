import unittest
from dataclasses import replace
from pathlib import Path

from vision_model_selector.budget import budget_violations, compare_candidate_budgets
from vision_model_selector.config import load_experiment_config


ROOT = Path(__file__).resolve().parents[1]


class BudgetTests(unittest.TestCase):
    def test_example_candidates_are_matched(self) -> None:
        config = load_experiment_config(ROOT / "configs" / "cifar10_matched.toml")
        comparison = compare_candidate_budgets(
            config.candidates,
            parameter_tolerance=config.project.parameter_tolerance,
            training_flops_tolerance=config.project.training_flops_tolerance,
        )

        self.assertTrue(comparison.parameters_matched)
        self.assertTrue(comparison.training_flops_matched)
        self.assertTrue(comparison.fully_matched)

    def test_hard_latency_limit_is_reported(self) -> None:
        config = load_experiment_config(ROOT / "configs" / "cifar10_matched.toml")
        candidate = config.candidates[1]
        strict_task = replace(config.task, max_latency_ms=4.0)

        self.assertTrue(any("latency" in item for item in budget_violations(candidate, strict_task)))


if __name__ == "__main__":
    unittest.main()

