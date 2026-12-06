"""Sample spikes from the two released eLife Fig. 4 parameter runs on the compute server."""
import argparse
import hashlib
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from figure4_backend import figure4_backend

SOURCE = "b57e978dee1f3a843e74b30a395d999f54e252fc739aecec3ef9373d5eee04d5"
REPEATS = 512
BIN = 10


def collect(script, output, backend="canns"):
    assert hashlib.sha256(script.read_bytes()).hexdigest() == SOURCE
    src = script.read_text()
    imports, first, second = src.split("\nN = 512\n")
    sys.path.insert(0,str(script.resolve().parent))
    rng = np.random.default_rng(42)
    out = {}
    for group, section, pool in [("uni",second,"unimodals"),("bi",first,"bimodals")]:
        # Execute the original integration and cell classification; omit figure styling.
        env = {"__name__":"__main__"}
        block = imports + "\nN = 512\n" + section.split("spec = np.fft.fft",1)[0]
        with figure4_backend(backend):
            exec(compile(block,str(script),"exec"),env)
        candidates=env[pool]
        phase=(env["phases"]+155.)%360.  # Fig. 4g/h: +310 bins at 0.5 degree.
        for col, fraction in enumerate((1/3,2/3)):
            neuron=int(candidates[int(len(candidates)*fraction)])
            rate=env["U_profile"][:,neuron]
            distance=np.angle(np.exp(1j*(env["positions"]-env["coordinatex"][neuron])))
            expected=rate*(env["dt"]/1000)*REPEATS
            # Superposition of independent inhomogeneous Poisson realizations.
            sampled=rng.poisson(expected)
            phases=np.repeat(phase,sampled)
            pos=np.repeat(distance/env["placefield"],sampled)
            edges=np.arange(0,361,BIN)
            hist=np.histogram(phases,edges)[0]
            assert hist.sum()==sampled.sum() and sampled.sum()>0
            q=f"{group}{col}"
            out.update({q+"_pos":pos,q+"_phase":phases,q+"_hist":hist,q+"_expected":np.histogram(phase,edges,weights=expected)[0],q+"_cell":neuron})
            smooth=gaussian_filter1d(out[q+"_expected"],1.5,mode="wrap")
            peaks=find_peaks(np.tile(smooth,3),prominence=.1*np.ptp(smooth),distance=5)[0]
            modes=[int(i%len(smooth)*BIN+BIN/2) for i in peaks if len(hist)<=i<2*len(hist)]
            print(group,env["mbar"],neuron,"spikes",hist.sum(),"maxima (degree)",modes,flush=True)
        del env
    np.savez_compressed(output,**out,bin_deg=BIN,repeats=REPEATS,seed=42)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("script",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--backend", choices=("canns", "numpy"), default="canns")
    args=p.parse_args();collect(args.script,args.out,args.backend)
