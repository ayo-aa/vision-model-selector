import subprocess
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "reports" / "figures"
GENERATOR = ROOT / "scripts" / "generate_result_figures.py"


class ResultFigureTests(unittest.TestCase):
    def test_committed_figures_match_checked_in_evidence(self) -> None:
        completed = subprocess.run(
            [sys.executable, str(GENERATOR), "--check"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )

        self.assertIn("Checked", completed.stdout)

    def test_figures_have_accessible_svg_metadata(self) -> None:
        namespace = {"svg": "http://www.w3.org/2000/svg"}
        for name in (
            "scratch-study-outcomes.svg",
            "selector-margin-decomposition.svg",
        ):
            root = ET.parse(FIGURES / name).getroot()
            self.assertEqual(root.attrib.get("role"), "img")
            self.assertEqual(
                root.attrib.get("aria-labelledby"),
                "chart-title chart-description",
            )
            self.assertIsNotNone(root.find("svg:title", namespace))
            self.assertIsNotNone(root.find("svg:desc", namespace))


if __name__ == "__main__":
    unittest.main()
