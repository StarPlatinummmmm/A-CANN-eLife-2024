"""Check the tabulated phase grid against independent NumPy trajectories."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from measure_grid import measure
from reference_ring import simulate


def run(out):
    grid=pd.read_csv(out/"measured/grid.csv.gz").set_index("name")
    # A fixed interior/corner sample plus the sole 10 s unconverged point.
    names=[f"grid-{a}-{m}" for a in (50,105,160) for m in (90,135,180)]+["grid-101-97"]
    points=grid.loc[names]
    trace,_=simulate(points.m.to_numpy(),points.alpha.to_numpy(),.0015)
    rows=[]
    for j,(name,r) in enumerate(points.iterrows()):
        cue,center,peak,total=trace[:,j].T
        offset=(center-cue+np.pi)%(2*np.pi)-np.pi
        data=np.column_stack((offset,peak,total))
        check=measure(data,r.to_dict())
        rec=dict(name=name,numpy_state=check["state"],fft_state=r.state)
        for key in ("mean_total_rate","mean_peak_rate","span_rad","frequency_hz","mean_offset_rad"):
            rec[key+"_delta"]=check[key]-r[key]
        rows.append(rec)
    pd.DataFrame(rows).to_csv(out/"independent-check.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    run(p.parse_args().out)
