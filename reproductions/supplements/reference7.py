"""Read the blue trace on PDF p. 38; compare simulated sums under two explicit units."""

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.signal import find_peaks

OUT = Path(__file__).resolve().parents[2] / "build/reproduction/supplements"
PDF_SHA = "53aa0ce7cbac0952d0e898e319a433081d79e321b6153bd301155231cc7adc3e"


def main(pdf, out):
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != PDF_SHA:
        raise ValueError("Pixel calibration requires the verified 41-page edition.")
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "page"
        subprocess.run(
            [
                "pdftoppm",
                "-f",
                "38",
                "-l",
                "38",
                "-singlefile",
                "-scale-to",
                "1350",
                "-png",
                str(pdf),
                str(base),
            ],
            check=True,
        )
        rgb = np.asarray(Image.open(base.with_suffix(".png")).convert("RGB"))
    if rgb.shape != (1350, 1044, 3):
        raise ValueError("Unexpected published plate size")
    cut = rgb[788:1069, 355:752]
    blue = (cut[:, :, 2] > 160) & (cut[:, :, 0] < 100) & (cut[:, :, 1] < 120)
    # Median stroke ordinate per column; narrow troughs are subject to stroke width.
    rate = (
        (280 - np.array([np.median(np.flatnonzero(col)) for col in blue.T])) * 200 / 280
    )
    t = np.arange(len(rate)) * 1000 / 397
    compare(t, rate, out, {"pdf_sha256": PDF_SHA})


def compare(t, rate, out, source):
    """Align freshly simulated sums with the digitized paper trace."""
    peaks = find_peaks(rate, prominence=25)[0]
    comparison = {
        **source,
        "reference_hz": 1000 / np.diff(t[peaks]).mean(),
        "reference_interior_peaks": len(peaks),
        "reference_min_hz": rate.min(),
        "reference_max_hz": rate.max(),
        "conditions": {},
    }
    columns = [t, rate]
    names = ["paper_time_ms", "paper_median_stroke_hz"]
    with np.load(out / "fig7-data.npz") as d:
        for tag in ("fig3", "fig4", "fig4bdf"):
            ts = d[tag + "t"] - d[tag + "t"][0]
            raw = d[tag + "total"]
            # Only the starting phase is arbitrary. One period search; no time stretching.
            period = (
                1000
                / json.loads((out / "fig7-metrics.json").read_text())["metrics"][tag][
                    "hz"
                ]
            )
            for scale in (1000, 5000):
                shifts = np.arange(0, period, 0.1)
                waves = np.interp(t[None, :] + shifts[:, None], ts, scale * raw)
                err = np.mean((waves - rate) ** 2, axis=1)
                best = int(err.argmin())
                key = f"{tag}_x{scale}"
                comparison["conditions"][key] = {
                    "shift_ms": shifts[best],
                    "rmse_hz": np.sqrt(err[best]),
                    "sum_min_hz": scale * raw.min(),
                    "sum_max_hz": scale * raw.max(),
                }
                columns.append(waves[best])
                names.append(key)
    np.savetxt(
        out / "fig7-reference.csv",
        np.column_stack(columns),
        fmt="%.8g",
        header=",".join(names),
        comments="",
        delimiter=",",
    )
    (out / "fig7-reference.json").write_text(json.dumps(comparison, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("pdf", type=Path, nargs="?")
    source.add_argument("--reference-csv", type=Path, help="Reuse the two digitized paper columns")
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    if args.reference_csv:
        paper = np.genfromtxt(args.reference_csv, delimiter=",", names=True)
        source = {"reference_csv_sha256": hashlib.sha256(args.reference_csv.read_bytes()).hexdigest()}
        compare(paper["paper_time_ms"], paper["paper_median_stroke_hz"], args.out, source)
    else:
        main(args.pdf, args.out)
