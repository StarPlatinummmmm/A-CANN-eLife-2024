"""Compare two build_web outputs using pre-render model data, including event identity."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np


def compare(reference, candidate):
    report = {}
    for name in ("elife-fig2f", "elife-fig3cde", "elife-fig3e-peaks"):
        def table(root):
            return np.genfromtxt(root / "products/linear" / (name + ".csv"),
                                 delimiter=",", names=True)
        before, after = table(reference), table(candidate)
        assert before.dtype.names == after.dtype.names and before.shape == after.shape
        report[name] = {"rows": len(after)}
        for key in before.dtype.names:
            np.testing.assert_allclose(after[key], before[key], atol=1e-8, rtol=0,
                                       err_msg=f"{name}/{key}")
            report[name][key] = float(np.max(np.abs(after[key] - before[key])))
    for filename in ("maze-frames.npz", "spikes.npz"):
        with np.load(reference / "products" / filename) as old, np.load(candidate / "products" / filename) as new:
            assert set(new.files) == set(old.files)
            report[filename] = {}
            for key in old.files:
                a, b = old[key], new[key]
                if filename == "spikes.npz" and key.endswith("_expected"):
                    # Fractional Poisson expectations in units of spikes per phase bin.
                    np.testing.assert_allclose(b, a, atol=.01, rtol=0, err_msg=key)
                elif filename == "spikes.npz" or key in ("time", "bounds", "peaks") or a.dtype.kind in "biu":
                    np.testing.assert_array_equal(b, a, err_msg=key)
                else:
                    np.testing.assert_allclose(b, a, atol=1e-7, rtol=1e-9, err_msg=key)
                report[filename][key] = float(np.max(np.abs(b.astype(float) - a.astype(float))))
            if filename == "maze-frames.npz":
                sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproductions/tmaze"))
                from alternation import summarize
                before, old_events = summarize(old["trace"])
                after, new_events = summarize(new["trace"])
                np.testing.assert_array_equal(new_events, old_events)
                sequence = after["branch_sequence"]
                assert sequence == before["branch_sequence"] == "LR"*9
                report[filename]["arms"] = sequence
                report[filename]["arm_peak_times_s"] = new["trace"][new_events, 0].tolist()
    def read_js(root, name):
        path = root / "site/atlas/joint-study" / name
        return json.loads(path.read_text().partition("=")[2].strip().rstrip(";"))
    for name, fields in (
        ("elife-fig2g-frames.js", ("m","alpha","span","u","input","peakIndex")),
        ("linear-trace-peak-times.js", ("t","input","center","activity","zeroRate","events")),
    ):
        old, new = read_js(reference, name), read_js(candidate, name)
        for key in fields:
            np.testing.assert_allclose(new[key], old[key], atol=1e-8, rtol=0, err_msg=f"{name}/{key}")
        report[name] = {"checked": list(fields)}
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("numpy_build", type=Path)
    p.add_argument("canns_build", type=Path)
    args = p.parse_args()
    print(json.dumps(compare(args.numpy_build, args.canns_build), indent=2))
