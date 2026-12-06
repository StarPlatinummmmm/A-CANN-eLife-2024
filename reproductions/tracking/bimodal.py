"""Run the common eLife Fig. 4g–h / NeurIPS Fig. 5 script with headless exports."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


from figure4_backend import figure4_backend

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--script", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--backend", choices=("canns", "numpy"), default="canns")
    args = p.parse_args()
    script = args.script.resolve(strict=True)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    os.chdir(out)
    sys.path.insert(0,str(script.parent))
    # The source predates removal of the np.int alias to the Python int type.
    np.int = int
    np.random.seed(42)
    with figure4_backend(args.backend):
        values = runpy.run_path(str(script), run_name="__main__")
    figures = plt.get_fignums()
    if not figures:
        raise ValueError("The author script produced no figures")
    for i in figures:
        plt.figure(i).savefig(out / f"figure-{i:02d}.png",dpi=135)
    arrays = {k:v for k,v in values.items() if isinstance(v,np.ndarray)
              and v.dtype.kind in "bufi" and v.nbytes < 6000000 and not k.startswith("_")}
    np.savez_compressed(out / "panel-data.npz", **arrays)
    summary = dict(figures=figures, arrays={k:list(v.shape) for k,v in arrays.items()},
                   seed=42,source_sha256=hashlib.sha256(script.read_bytes()).hexdigest())
    (out / "complete.json").write_text(json.dumps(summary,indent=2) + "\n")


if __name__ == "__main__":
    main()
