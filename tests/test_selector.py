import unittest
from dataclasses import replace
from pathlib import Path

from vision_model_selector.config import load_experiment_config
from vision_model_selector.report import render_json, render_markdown
from vision_model_selector.schema import Architecture, Priorities
from vision_model_selector.selector import select_model


ROOT = Path(__file__).resolve().parents[1]


def example_config():
    return load_experiment_config(ROOT / "configs" / "cifar10_matched.toml")


class SelectorTests(unittest.TestCase):
    def test_example_selects_latency_efficient_cnn(self) -> None:
        report = select_model(example_config())

        self.assertEqual(report.selected_name, "small-cnn")
        self.assertIs(report.selected_architecture, Architecture.CNN)
        self.assertTrue(report.budget.fully_matched)

    def test_changing_declared_priorities_can_change_selection(self) -> None:
        base = example_config()
        quality_first = replace(
            base,
            priorities=Priorities(
                quality=0.85,
                robustness=0.10,
                calibration=0.05,
                latency=0.0,
                model_size=0.0,
            ),
        )

        report = select_model(quality_first)
        self.assertEqual(report.selected_name, "tiny-vit")

    def test_hard_constraints_exclude_candidate(self) -> None:
        base = example_config()
        constrained = replace(base, task=replace(base.task, max_latency_ms=3.0))

        report = select_model(constrained)
        self.assertEqual(report.selected_name, "small-cnn")
        self.assertEqual(report.excluded[0].name, "tiny-vit")
        self.assertIn("latency", report.excluded[0].reasons[0])

    def test_reports_include_integrity_metadata(self) -> None:
        base = example_config()
        report = select_model(base)

        markdown = render_markdown(report, base)
        json_report = render_json(report, base)
        self.assertIn("Evaluation fingerprint", markdown)
        self.assertIn("Training-FLOP gap", markdown)
        self.assertIn(report.evaluation_fingerprint, json_report)
        self.assertIn('"fully_matched": true', json_report)
        self.assertIn("may be illustrative", markdown)

    def test_reports_recognize_aggregated_repeated_runs(self) -> None:
        base = example_config()
        measured = replace(
            base,
            candidates=tuple(
                replace(candidate, notes="Aggregated from 3 completed runs")
                for candidate in base.candidates
            ),
        )
        report = select_model(measured)

        markdown = render_markdown(report, measured)
        json_report = render_json(report, measured)
        self.assertIn("verified repeated-run measurements", markdown)
        self.assertIn("verified repeated-run measurements", json_report)
        self.assertNotIn("replace them with verified repeated runs", markdown)


if __name__ == "__main__":
    unittest.main()
