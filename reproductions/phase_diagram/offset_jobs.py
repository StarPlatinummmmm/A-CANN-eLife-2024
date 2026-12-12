"""Appendix 2 comparisons reconstructed from the historical oscillator parameter scans."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from measure_grid import read_job,measure


def generate(root):
    directory=root/"offset"
    directory.mkdir(exist_ok=True)
    for name,values in (("speed",np.linspace(.4/144*.3,.4/144*.6,20)),
                        ("alpha",np.linspace(.16,.38,20)),("m",np.linspace(1.,3.5,26))):
        jobs=[]
        for j,val in enumerate(values):
            # Historical tau=1 time maps to 3 ms. Fixed input speed on the alpha
            # sweep gives d0=.04. Use the same speed for the caption-range m sweep.
            alpha,m,v=.19,150/48,.4/144*.1
            if name=="speed":v=val
            elif name=="alpha":alpha=val
            else:m=val
            jobs.append(f"offset/{name}-{j}.bin {alpha:.16g} {m:.16g} {v:.16g} .4 27000 0\n")
        (directory/(name+".txt")).write_text("".join(jobs))


def read(root):
    rows=[]
    for block in sorted((root/"offset").glob("*.txt")):
        for path,cfg in read_job(block):
            series=np.fromfile(root/path,"<f8").reshape(9000,3)
            rows.append(dict(scan=block.stem,**cfg,**measure(series,cfg)))
    pd.DataFrame(rows).to_csv(root/"measured/appendix-offset.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--prepare",action="store_true")
    a=p.parse_args()
    (generate if a.prepare else read)(a.root)
