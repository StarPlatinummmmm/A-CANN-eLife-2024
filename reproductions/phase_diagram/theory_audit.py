"""Report formula residuals under both J0 conventions and on matched oscillatory points."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np


def run(out):
    grid=pd.read_csv(out/"measured/grid.csv.gz").assign(group="paper-grid")
    slices=pd.read_csv(out/"measured/slices.csv")
    all_points=pd.concat([grid,slices],ignore_index=True)
    frames=[]
    by_domain=[]
    for j0 in (1.,.2):
        data=all_points[["name","group","alpha","m","speed","state","frequency_hz","span_rad",
                         "mean_offset_rad","resolution_hz"]].copy()
        au=(j0/(2*np.sqrt(np.pi)*.4*5)+data.alpha)/(1+data.m)
        av=np.sqrt((3*au/144+data.alpha)*data.m*au)
        data["formula_J0"]=j0
        data["A85_positive"]=8*.4**2*np.log(data.m*au/av)>(144*data.speed)**2
        data["frequency_residual_hz"]=data.frequency_hz-1000/(2*np.pi)*np.sqrt(data.alpha/(3*144*au))
        data["offset_residual_rad"]=data.mean_offset_rad-144*data.speed
        frames.append(data)
        for group,s in data.groupby("group"):
            valid=s[s.state=="oscillatory"]
            for tag,points in (("all",valid),("span<=a",valid[valid.span_rad<=.4]),
                               ("a<span<=2a",valid[(valid.span_rad>.4)&(valid.span_rad<=.8)]),
                               ("span>2a",valid[valid.span_rad>.8])):
                freq=points.frequency_residual_hz
                offset=points.offset_residual_rad
                by_domain.append(dict(J0=j0,group=group,span_band=tag,n=len(points),
                                      median_error_hz=freq.median(),rms_error_hz=np.sqrt(np.mean(freq**2)),
                                      min_error_hz=freq.min(),max_error_hz=freq.max(),
                                      within_one_fourier_bin=(abs(freq)<=points.resolution_hz).sum(),
                                      median_offset_error_rad=offset.median(),min_offset_error_rad=offset.min(),
                                      max_offset_error_rad=offset.max()))
    pd.concat(frames).to_csv(out/"formula-points.csv.gz",index=False)
    pd.DataFrame(by_domain).to_csv(out/"formula-errors.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    run(p.parse_args().out)
