"""Classify measured relative trajectories, retaining author-span and theory comparisons."""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import detrend

CADENCE_MS=3.


def theory(alpha,m,speed):
    # Eq. A79 uses the effective J0 = g * J0 in the released frequency script.
    au=(1/(2*np.sqrt(np.pi)*.4*5)+alpha)/(1+m)
    av=np.sqrt((3*au/144+alpha)*m*au)
    margin=8*.4**2*np.log(m*au/av)-(144*speed)**2
    frequency=1000/(2*np.pi)*np.sqrt(alpha/(3*144*au))
    return au,margin,frequency


def read_job(path):
    for line in path.read_text().splitlines():
        name,alpha,m,speed,width,duration,seq=line.split()
        yield Path(name),dict(alpha=float(alpha),m=float(m),speed=float(speed),width=float(width),
                              duration_ms=float(duration),sequential=int(seq))


def measure(series,config):
    t=np.arange(1,len(series)+1)*CADENCE_MS
    keep=t>=4500
    offset,peak,total=series[keep].T
    continuous=np.unwrap(offset)
    n=len(offset)
    h=n//2
    span=np.ptp(continuous)
    drift=(continuous[-1]-continuous[0])/((n-1)*CADENCE_MS/1000)
    slips=np.ptp(continuous)>=2*np.pi
    std1,std2=continuous[:h].std(),continuous[h:].std()
    stable_amplitude=abs(std1-std2)<=max(.01,.2*max(std1,std2))
    data=detrend(continuous)*np.hanning(n)
    power=abs(np.fft.rfft(data))**2
    power[0]=0
    k=power.argmax()
    resolution=1000/(n*CADENCE_MS)
    fraction=power[max(1,k-1):k+2].sum()/max(power.sum(),1e-100)
    hz=k*resolution
    circular=np.angle(np.exp(1j*offset).mean())
    mean=(continuous.mean()+np.pi)%(2*np.pi)-np.pi
    if peak.max()<1e-12:
        state="silent"
    elif slips:
        state="traveling"
    elif not stable_amplitude:
        state="unconverged"
    elif span<=.1:
        state="smooth"
    elif fraction>=.5 and k>=3:
        state="oscillatory"
    else:
        state="unclassified"
    cue=(-5*np.pi/8+(t[keep]+config.get("start_ms",0.))*config["speed"]+np.pi)%(2*np.pi)-np.pi
    center=(offset+cue+np.pi)%(2*np.pi)-np.pi
    center=np.where((cue>np.pi-.8)&(center< -np.pi+.8),center+2*np.pi,center)
    center=np.where((center>np.pi-.8)&(cue< -np.pi+.8),center-2*np.pi,center)
    legacy_span=np.ptp(center-cue)
    span_rule="traveling" if legacy_span>1 else "oscillatory" if legacy_span>.1 else "smooth"
    au,margin,pred=theory(config["alpha"],config["m"],config["speed"])
    return dict(state=state,author_span_state=span_rule,author_span_rad=legacy_span,span_rad=span,drift_rad_s=drift,mean_offset_rad=mean,circular_offset_rad=circular,
                offset_sd_first=std1,offset_sd_last=std2,
                mean_peak_rate=peak.mean(),mean_total_rate=total.mean(),n_samples=n,
                spectral_peak_hz=hz,three_bin_power_fraction=fraction,resolution_hz=resolution,
                frequency_hz=hz if state=="oscillatory" else np.nan,au_A79=au,
                A85_margin_rad2=margin,theory_hz=pred,theory_offset_rad=144*config["speed"],
                frequency_error_hz=hz-pred if state=="oscillatory" else np.nan,
                offset_error_rad=mean-144*config["speed"] if state=="oscillatory" else np.nan)


def run(root,out):
    out.mkdir(exist_ok=True,parents=True)
    records=[]
    trace_archive={}
    files=[]
    for jobs in sorted((root/"jobs").glob("*.txt")):
        for path,config in read_job(jobs):
            raw=(root/path).read_bytes()
            n_expected=round(config["duration_ms"]/.3)//10
            series=np.frombuffer(raw,dtype="<f8").reshape(n_expected,3)
            if not np.isfinite(series).all():
                raise ValueError(path)
            name=path.stem
            files.append(sha256(raw).hexdigest()+"  "+path.as_posix())
            row=dict(name=name,group=jobs.stem,mbar=config["m"]*48,**config,**measure(series,config))
            if name.startswith(("width-","strength-")):
                tail=series[int(.75*len(series)):]
                row["author_excerpt_span_rad"]=np.ptp(np.unwrap(tail[:len(tail)//15,0]))
                row["last_quarter_span_rad"]=np.ptp(np.unwrap(tail[:,0]))
            if not name.startswith("grid-"):
                trace_archive[name]=series[::10].astype("float32")
            records.append(row)
    table=pd.DataFrame(records)
    grid=table[table.name.str.startswith("grid-")].sort_values(["alpha","m"])
    if len(grid)!=10101 or grid.duplicated(["alpha","m"]).any():
        raise ValueError("Missing or duplicated grid points")
    states=grid.state.to_numpy().reshape(111,91)
    boundary=np.zeros_like(states,dtype=bool)
    for axis in (0,1):
        a,b=(slice(1,None),slice(None)),(slice(None,-1),slice(None))
        if axis:
            a,b=a[::-1],b[::-1]
        unequal=states[a]!=states[b]
        boundary[a]|=unequal
        boundary[b]|=unequal
    for name in grid.name[boundary.ravel()]:
        # Every boundary point retains offset + population at the original 3 ms cadence.
        trace_archive[name]=np.fromfile(root/"raw"/(name+".bin"),"<f8").reshape(-1,3).astype("float32")
    grid=grid.assign(boundary=boundary.ravel())
    grid.to_csv(out/"grid.csv.gz",index=False)
    table[~table.name.str.startswith("grid-")].to_csv(out/"slices.csv",index=False)
    grid[grid.group=="coarse"].to_csv(out/"coarse.csv",index=False)
    np.savez_compressed(out/"boundary_and_slices.npz",**trace_archive)
    (out/"raw-sha256.txt").write_text("\n".join(files)+"\n")
    print(grid.state.value_counts(), "boundary points", boundary.sum())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    run(args.root,args.out)
