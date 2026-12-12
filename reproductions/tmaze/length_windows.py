"""Tabulate period-two modulation before and after the first decoded arm cycle."""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
from scipy.signal import detrend


def run(out):
    cycles=pd.read_csv(out/"cycles.csv")
    runs=pd.read_csv(out/"runs.csv")
    rows=[]
    for run in runs.itertuples():
        c=cycles[(cycles.condition==run.condition)&(cycles.seed==run.seed)]
        idx=np.flatnonzero(c.arm.isin(["L","R"]))
        cut=idx[0] if len(idx) else len(c)
        for name,block in (("pre_arm",c.iloc[:cut]),("from_first_arm",c.iloc[cut:])):
            lengths=block.max_cue_distance.to_numpy()
            r,contrast=np.nan,np.nan
            if len(lengths)>=4:
                resid=detrend(lengths)
                if resid.std()>1e-8:
                    r=np.corrcoef(resid[1:],resid[:-1])[0,1]
                    contrast=resid[::2].mean()-resid[1::2].mean()
            rows.append(dict(condition=run.condition,seed=run.seed,window=name,n=len(lengths),
                             lag1_r=r,odd_even_residual_rad=contrast))
    pd.DataFrame(rows).to_csv(out/"length-windows.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    run(p.parse_args().out)
