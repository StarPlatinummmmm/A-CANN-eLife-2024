"""Prepare independent FFTW jobs in an empty or existing run directory."""
from pathlib import Path
import argparse
import numpy as np


def generate(root, grid_only=False):
    for directory in ("jobs", "raw"):
        (root/directory).mkdir(parents=True, exist_ok=True)
    groups = {}

    def add(group, name, alpha, m, speed=.0015, width=.4, duration=10000., sequential=0):
        groups.setdefault(group, []).append(
            f"raw/{name}.bin {alpha:.16g} {m:.16g} {speed:.16g} {width:.16g} {duration:.16g} {sequential}\n")

    for a in range(50,161):
        for m in range(90,181):
            coarse = a%10==0 and m%10==0
            add("coarse" if coarse else f"row-{a:03d}", f"grid-{a}-{m}", a/1000, m/100)
    # Author h/i slices across the plotted source indices including endpoints.
    alpha = np.linspace(.14,.35,200)
    m = np.linspace(80,200,200)/48
    for j in range(29,150):
        add("slice-alpha", f"alpha-{j}", alpha[j], m[92], 4.36/3000, duration=27000)
    for j in range(34,150):
        add("slice-m", f"m-{j}", alpha[74], m[j], 4.36/3000, duration=27000)
    for j,v in enumerate(np.linspace(.0005,.0025,11)):
        add("speed","speed-"+str(j),.19,3.02,v)
    for j,b in enumerate(np.linspace(.2,.6,10)):
        add("width","width-"+str(j),.19,130/48,.4/144*.55,b,8*np.pi/(.4/144*.55),1)
    for j,mv in enumerate(np.linspace(1.5,3.,10)):
        add("strength","strength-"+str(j),.19,mv,.4/144*.55,.4,8*np.pi/(.4/144*.55),1)
    for group,rows in groups.items():
        if grid_only and group != "coarse" and not group.startswith("row-"):
            continue
        (root/"jobs"/(group+".txt")).write_text("".join(rows))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--grid-only", action="store_true", help="Write only the primary 10,101 conditions")
    args = p.parse_args()
    generate(args.out, args.grid_only)
