"""Recompute the main Figure 6 spectra, silencing trials and recovery readouts."""

import argparse
from pathlib import Path
import subprocess
import sys

from figure6 import render
from figures import spectra, recovery


def main(out):
    here = Path(__file__).resolve().parent
    data = out / "data"
    for script, option in (
        ("spectra.py", "--out"),
        ("silence.py", "--out"),
        ("recovery.py", "--data"),
    ):
        subprocess.run([sys.executable, here / script, option, data], check=True)
    render(data, out)
    spectra(data, out)
    recovery(data, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    main(parser.parse_args().out)
