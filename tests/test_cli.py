import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from vision_model_selector.cli import main


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "cifar10_matched.toml"


class CliTests(unittest.TestCase):
    def test_validate_command(self) -> None:
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            exit_code = main(["validate", "--config", str(CONFIG)])

        self.assertEqual(exit_code, 0)
        self.assertIn("Valid: cifar10-matched-budget-example", stdout.getvalue())
        self.assertIn("Evaluation fingerprint:", stdout.getvalue())

    def test_recommend_writes_json(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "report.json"
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                exit_code = main(
                    [
                        "recommend",
                        "--config",
                        str(CONFIG),
                        "--format",
                        "json",
                        "--output",
                        str(output_path),
                    ]
                )

            self.assertEqual(exit_code, 0)
            payload = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["selected"]["name"], "small-cnn")
            self.assertIn(f"Wrote {output_path}", stdout.getvalue())

    def test_init_trace_command(self) -> None:
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            exit_code = main(
                ["init-trace", "--fan-in", "100", "--depth", "2", "--preset", "he"]
            )

        self.assertEqual(exit_code, 0)
        self.assertIn("per-layer multiplier=1.0000", stdout.getvalue())
        self.assertIn("approximately stable", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()

