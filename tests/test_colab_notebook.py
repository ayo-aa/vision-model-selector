import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "colab_runner.ipynb"


class ColabNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))

    def test_checked_in_notebook_has_no_execution_state(self) -> None:
        for cell in self.notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            self.assertIsNone(cell["execution_count"])
            self.assertEqual(cell["outputs"], [])

    def test_training_cell_streams_output_and_cleans_up_interruptions(self) -> None:
        source = next(
            "".join(cell["source"])
            for cell in self.notebook["cells"]
            if "# @title 4." in "".join(cell.get("source", []))
        )

        for expected in (
            "subprocess.Popen(",
            'environment["PYTHONUNBUFFERED"] = "1"',
            "stderr=subprocess.STDOUT",
            'print(line, end="", flush=True)',
            "start_new_session=True",
            "os.killpg(process.pid",
            "except KeyboardInterrupt:",
            "stop_process_group(process)",
        ):
            self.assertIn(expected, source)
        self.assertNotIn("subprocess.run(command", source)


if __name__ == "__main__":
    unittest.main()
