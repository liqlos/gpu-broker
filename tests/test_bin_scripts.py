import ast
import subprocess
import sys
import unittest
from pathlib import Path

BIN = Path(__file__).resolve().parent.parent / "bin"


class BinScriptTests(unittest.TestCase):
    def test_commands_parse(self):
        for name in ("gpu", "gpuq"):
            with self.subTest(name=name):
                ast.parse((BIN / name).read_text(encoding="utf-8"))

    def test_gpuq_help_runs(self):
        result = subprocess.run([sys.executable, str(BIN / "gpuq"), "submit", "--help"], capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--shareable", result.stdout)


if __name__ == "__main__":
    unittest.main()
