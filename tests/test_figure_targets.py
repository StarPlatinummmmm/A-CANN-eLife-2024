"""Fast regression checks for the primary grid and figure-specific CLIs."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class FigureTargets(unittest.TestCase):
    def test_phase_redraw_uses_all_saved_points(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, ROOT / "reproduce.py", "phase", "--out", tmp], check=True)
            out = Path(tmp) / "phase"
            saved = ROOT / "reference/phase-map.json"
            grid = json.loads((out / "phase-map.json").read_text())
            self.assertEqual(grid, json.loads(saved.read_text()))
            self.assertEqual(len(grid["alpha"]) * len(grid["m"]), 10101)
            for ext in ("pdf", "svg", "png"):
                self.assertGreater((out / f"phase-map.{ext}").stat().st_size, 0)

    def test_recompute_schedules_each_grid_point_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = ROOT / "reproductions/phase_diagram/grid_jobs.py"
            subprocess.run([sys.executable, script, tmp, "--grid-only"], check=True)
            rows = [line.split() for job in (Path(tmp) / "jobs").glob("*.txt")
                    for line in job.read_text().splitlines()]
            self.assertEqual(len(rows), 10101)
            self.assertEqual(
                {(float(row[1]), float(row[2])) for row in rows},
                {(a / 1000, m / 100) for a in range(50, 161) for m in range(90, 181)},
            )
            self.assertEqual(len({row[0] for row in rows}), 10101)

    def test_fixed_solver_targets_reject_backend_override(self):
        for target, backend in (("phase", "numpy"), ("fig6", "numpy"), ("supplements", "canns")):
            with self.subTest(target=target):
                result = subprocess.run(
                    [sys.executable, ROOT / "reproduce.py", target, "--backend", backend],
                    capture_output=True, text=True,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn("omit --backend", result.stderr)
