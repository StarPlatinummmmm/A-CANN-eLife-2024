"""Check the supported Appendix 1 figures through the public entry points."""

import json
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "reproductions/supplements"
DATA = ROOT / "tests/fixtures/supplements"


class SupplementScope(unittest.TestCase):
    def test_publication_media(self):
        manifest = json.loads((ROOT / "reference/publication-sha256.json").read_text())
        self.assertIn("fig6.jpg", manifest)
        self.assertEqual(
            {name for name in manifest if name.startswith("app1-")},
            {f"app1-fig{n}.jpg" for n in (1, 2, 3, 4, 5, 7, 8, 9, 10)},
        )

    def test_reject_open_field_before_writing(self):
        with tempfile.TemporaryDirectory() as temp:
            for script in ("simulate.py", "plot.py"):
                with self.subTest(script=script):
                    result = subprocess.run(
                        [sys.executable, SCRIPTS / script, "6", "--out", temp],
                        capture_output=True, text=True,
                    )
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertEqual(list(Path(temp).iterdir()), [])

    def test_default_replot_from_small_samples(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            shutil.copytree(DATA, out, dirs_exist_ok=True)
            shutil.copy(ROOT / "reference/fig7-reference.csv", out)
            subprocess.run([sys.executable, SCRIPTS / "plot.py", "--out", out], check=True)
            self.assertEqual(
                {p.name for p in out.glob("*.pdf")},
                {f"fig{n}.pdf" for n in (7, 8, 9, 10)},
            )
