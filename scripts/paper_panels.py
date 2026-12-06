"""Execute the nine released MATLAB panel entry points with the audited Octave adapter."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PANELS = "fig2cd fig2e fig2f fig3b fig3cde fig4ade fig4bdf fig4c fig5bcd".split()
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("octave_prefix", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--panel", choices=PANELS)
    args = p.parse_args()
    for name in ([args.panel] if args.panel else PANELS):
        original, = (ROOT / "author").rglob(name + ".m")
        subprocess.run([sys.executable, ROOT / "reproductions/tracking/matlab_panel.py",
                        "--source", original, "--octave-prefix", args.octave_prefix,
                        "--out", args.output / name], check=True)
