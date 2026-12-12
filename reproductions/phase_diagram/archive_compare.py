"""Extract historical numeric runs without editing or redistributing the MATLAB scripts."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat


def run(out,fig_code,si,source,older,octave,geo,paper):
    sources={}
    def register(tag,path):
        sources[tag]=dict(location=str(path).replace(str(Path.home()),"~"),
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size)
        return path
    for name in ("fig2cd","fig2e","fig2f","fig2ghi","fig5bcd","omega_simulate"):
        register("release-"+name,source/(name+".m"))
    for name in ("phase_diagram","frequency_diagram","track_state","frequency_cal","expectation2","Tmaze"):
        register("historical-"+name,fig_code/(name+".m"))
    for name in ("Ar_ratio","Ar_ratio_main"):
        register("appendix3-"+name,fig_code/(name+".m"))
    for name in ("SI_sweep_length","phase_diagram_SI","fig5bcd","expectation2"):
        register("supplement-"+name,si/(name+".m"))
    for name in ("euclidean","geodesic"):
        register("existing-"+name,geo/(name+".npz"))
    register("paper",paper)
    old_code=fig_code.parent/"code"
    for name in ("omega_search","omega_cal"):
        register("offset-"+name,old_code/(name+".m"))
    archive_m=loadmat(register("offset-m",old_code/"omega_m.mat"),squeeze_me=True)
    cols={k:archive_m[k] for k in ("m","mbar","alpha","v_ext","state","Ar_ratio","omega","c_0","d_0")}
    pd.DataFrame(cols).to_csv(out/"archived-offset-m.csv",index=False)
    archive_v=loadmat(register("offset-v",old_code/"omega_v.mat"),squeeze_me=True)
    cols={k:archive_v[k] for k in ("m","mbar","alpha","v_ext","state","omega","c_0")}
    pd.DataFrame(cols).to_csv(out/"archived-speed.csv",index=False)
    obs=loadmat(register("octave-fig2e",octave),squeeze_me=True)
    pd.DataFrame(dict(mbar=obs["Mbar"],m=obs["Mbar"]/48,octave_speed_rad_s=obs["v_int_s"]*1000)
                 ).to_csv(out/"archived-intrinsic.csv",index=False)
    old=loadmat(register("2022-omega",older/"omega_final.mat"),squeeze_me=True)
    slices=pd.read_csv(out/"measured/slices.csv")
    rows=[]
    for row in slices[slices.group.isin(["slice-alpha","slice-m"])].itertuples():
        i=np.argmin(abs(old["alpha"]-row.alpha))
        j=np.argmin(abs(old["m"]-row.m))
        np.testing.assert_allclose([old["alpha"][i],old["m"][j]],[row.alpha,row.m],rtol=0,atol=1e-12)
        rows.append(dict(name=row.name,alpha=row.alpha,m=row.m,archive_hz=old["omega"][i,j],
                         current_hz=row.frequency_hz,difference_hz=row.frequency_hz-old["omega"][i,j]))
    pd.DataFrame(rows).to_csv(out/"archived-frequency.csv",index=False)
    old_state=loadmat(register("historical-state",fig_code/"data/state_data.mat"),squeeze_me=True)
    old_freq=loadmat(register("historical-frequency",fig_code/"data/omega.mat"),squeeze_me=True)
    grid=pd.read_csv(out/"measured/grid.csv.gz").set_index(["alpha","m"])
    rows=[]
    for i,m in enumerate(old_state["mbar"]/48):
        for j,a in enumerate(old_state["alpha"]):
            key=(round(a,3),round(m,2))
            new=grid.loc[key]
            rows.append(dict(alpha=a,m=m,historical_state=old_state["state"][i,j],
                             historical_hz=old_freq["omega"][i,j],nearest_alpha=key[0],nearest_m=key[1],
                             current_state=new.state,current_hz=new.frequency_hz))
    pd.DataFrame(rows).to_csv(out/"historical-nearest.csv.gz",index=False)
    pd.DataFrame.from_dict(sources,orient="index").rename_axis("source").to_csv(out/"sources.csv")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("out","fig_code","si","source","older","octave","geo","paper"):
        p.add_argument(key,type=Path)
    run(**vars(p.parse_args()))
