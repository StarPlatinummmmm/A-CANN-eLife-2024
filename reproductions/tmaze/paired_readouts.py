"""Measure all retained traversals, complete longitudinal cycles and unmatched probes."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import correlate, correlation_lags, detrend, find_peaks
from alternation import DT, TAU_SEC, summarize

SAMPLE_S = DT*TAU_SEC


def rate_correlations(t, signals, period):
    curves, metrics = {}, {}
    for key, a, b in (("LL",0,0), ("RR",1,1), ("LR",0,1)):
        corr = correlate(signals[a], signals[b], method="fft")
        lag = correlation_lags(len(t),len(t))*SAMPLE_S
        scale = corr.max()
        corr = corr/scale if scale>0 else np.full_like(corr,np.nan)
        keep = abs(lag)<=.4
        curves["lag_s"], curves[key] = lag[keep], corr[keep]
        # Unconstrained strongest positive-lag local maximum in the figure window.
        peaks = find_peaks(corr)[0]
        peaks = peaks[(lag[peaks]>.015)&(lag[peaks]<=.4)]
        selected = peaks[np.argmax(corr[peaks])] if peaks.size else None
        delay = lag[selected] if selected is not None else np.nan
        metrics[key+"_lag_s"] = delay
        metrics[key+"_lag_cycles"] = delay/period if period>0 else np.nan
    return curves, metrics


def analyze(trace, pop, bias):
    t,cue,x,y,left,right = trace.astype(float).T
    bounds = find_peaks(-(x-cue),prominence=.04,distance=round(.045/SAMPLE_S))[0]
    period = np.median(np.diff(t[bounds])) if len(bounds)>1 else np.nan
    probes = [find_peaks(s,prominence=.05*s.max(),distance=round(.05/SAMPLE_S))[0]
              for s in (left,right)]
    curves, metrics = rate_correlations(t,(left,right),period)
    rows = []
    for j,(a,b) in enumerate(zip(bounds,bounds[1:])):
        window=slice(a,b)
        distance=np.hypot(x[window]-cue[window],y[window]-bias)
        l,r = np.max(y[window]), -np.min(y[window])
        side = ("both" if min(l,r)>=.3 else "L" if l>=.3 else "R" if r>=.3 else "none")
        counts = [np.sum((p>=a)&(p<b)) for p in probes]
        probe = ("both" if min(counts)>0 else "L" if counts[0] else "R" if counts[1] else "none")
        rows.append(dict(cycle=j,start=t[a],end=t[b],arm=side,probe=probe,
                         left_peaks=counts[0],right_peaks=counts[1],left_y=l,right_minus_y=r,
                         max_cue_distance=distance.max(),longitudinal_span=np.ptp((x-cue)[window])))
    arms=[r["arm"] for r in rows]
    pairs=[(a,b) for a,b in zip(arms,arms[1:]) if a in ("L","R") and b in ("L","R")]
    length=np.array([r["max_cue_distance"] for r in rows])
    # Remove the approach trend before checking cycle-to-cycle fluctuations.
    length_resid=detrend(length) if len(length)>2 else np.array([])
    metrics.update(left_peak_hz=left.max(),right_peak_hz=right.max(),
                   left_peak_count=len(probes[0]),right_peak_count=len(probes[1]),
                   left_median_peak_interval_s=np.median(np.diff(t[probes[0]])) if len(probes[0])>1 else np.nan,
                   right_median_peak_interval_s=np.median(np.diff(t[probes[1]])) if len(probes[1])>1 else np.nan,
                   n_complete=len(rows),period_s=period,n_missing_arm=arms.count("none"),
                   n_both_arms=arms.count("both"),n_unique_arm=arms.count("L")+arms.count("R"),
                   n_adjacent_unique=len(pairs),n_adjacent_opposite=sum(a!=b for a,b in pairs),
                   matching_probe=sum(r["arm"] in ("L","R") and r["probe"]==r["arm"] for r in rows),
                   n_no_probe=sum(r["probe"]=="none" for r in rows),
                   leading_unsegmented_s=t[bounds[0]]-t[0] if len(bounds) else t[-1]-t[0],
                   trailing_unsegmented_s=t[-1]-t[bounds[-1]] if len(bounds) else np.nan,
                   length_lag1_r=np.corrcoef(length_resid[1:],length_resid[:-1])[0,1]
                   if len(length_resid)>3 and length_resid.std()>1e-8 else np.nan,
                   length_odd_even_residual_rad=(length_resid[::2].mean()-length_resid[1::2].mean())
                   if len(length_resid)>3 else np.nan,
                   total_rate_mean=np.mean(pop[:,1]) if pop is not None else np.nan,
                   peak_rate_mean=np.mean(pop[:,0]) if pop is not None else np.nan)
    thresholds=[]
    for threshold in (.2,.3,.4):
        report,idx=summarize(trace,threshold)
        seq=report["branch_sequence"]
        thresholds.append(dict(threshold=threshold,sequence=seq,n=len(seq),first=seq[:1] or "none",
                               n_left=seq.count("L"),left_fraction=seq.count("L")/len(seq) if seq else np.nan,
                               n_transitions=report["transitions"],opposite=report["opposite_transitions"],
                               interval_s=report["median_event_interval_s"],
                               median_abs_y=np.median(abs(y[idx])) if idx else np.nan,
                               end_open=bool(abs(y[-1])>=threshold)))
    return metrics,rows,thresholds,curves


def run(out,archive):
    summaries,events,cycles=[],[],[]
    traces=sorted((out/"traces").glob("*.npz"))
    if {p.stem for p in traces} != {f"{name}-{s}" for name in ("half","midline","negative","off","positive")
                                     for s in range(87055,87065)}:
        raise ValueError("Expected all 50 paired traversals")
    traces+=sorted((out/"geometry").glob("*.npz"))
    if len(traces)!=60:
        raise ValueError("Expected 9 geometry controls and one noiseless run")
    corr_out=out/"correlations"
    corr_out.mkdir(exist_ok=True)
    sources=[(p.stem.rsplit("-",1)[0],p,False) for p in traces]
    for metric in ("euclidean","geodesic"):
        original=archive/(metric+".npz")
        sources.append((metric,original if original.is_file() else out/(metric+".npz"),True))
    for name,path,old in sources:
        with np.load(path) as d:
            if old:
                trace=d["trace"] if "trace" in d.files else d["samples"]
                # Keep the archived trace compact and independently accessible.
                if "trace" in d.files:
                    np.savez_compressed(out/(name+".npz"),samples=trace,seed=d["seed"])
            else:
                trace=d["samples"]
            common=dict(condition=name,seed=int(d["seed"]))
            metrics,rows,thresholds,curves=analyze(trace,None if old else d["population"],
                                                   -.02 if old else float(d["bias"]))
        summaries.append(common|metrics)
        cycles.extend(common|r for r in rows)
        events.extend(common|r for r in thresholds)
        np.savez_compressed(corr_out/(name+"-"+str(common["seed"])+".npz"),**curves)
    pd.DataFrame(summaries).to_csv(out/"runs.csv",index=False)
    pd.DataFrame(cycles).to_csv(out/"cycles.csv",index=False)
    pd.DataFrame(events).to_csv(out/"thresholds.csv",index=False)
    table=pd.DataFrame(summaries).set_index(["condition","seed"])
    fields=["n_complete","n_unique_arm","n_adjacent_opposite","peak_rate_mean","total_rate_mean"]
    diff=pd.concat({n:table.loc[n,fields]-table.loc["negative",fields] for n in
                    ("midline","positive","half","off")},names=["condition","seed"])
    diff.to_csv(out/"paired_differences.csv")
    visits=pd.DataFrame(events)
    merged=pd.DataFrame(summaries).merge(visits[visits.threshold==.3],on=["condition","seed"],
                                         validate="one_to_one")
    merged["first_left"]=(merged["first"]=="L").where(merged["n"]>0).astype(float)
    merged["entry_alternation"]=merged.opposite/merged.n_transitions.replace(0,np.nan)
    merged["cycle_coverage"]=merged.n_unique_arm/merged.n_complete.replace(0,np.nan)
    merged["probe_agreement"]=merged.matching_probe/merged.n_unique_arm.replace(0,np.nan)
    stats=[]
    rng=np.random.default_rng(219)
    def interval(name,field,values):
        x=np.asarray(values,float)
        x=x[np.isfinite(x)]
        if len(x):
            limits=np.quantile(rng.choice(x,(10000,len(x))).mean(axis=1),[.025,.975])
            stats.append(dict(condition=name,metric=field,n=len(x),mean=x.mean(),median=np.median(x),
                              minimum=x.min(),maximum=x.max(),mean_ci_low=limits[0],mean_ci_high=limits[1]))
        else:
            stats.append(dict(condition=name,metric=field,n=0))
    for name,s in merged.groupby("condition"):
        for field in ("n","first_left","left_fraction","entry_alternation","interval_s","median_abs_y",
                      "cycle_coverage","probe_agreement","LL_lag_cycles","RR_lag_cycles","LR_lag_cycles",
                      "length_lag1_r","total_rate_mean","left_peak_hz","right_peak_hz"):
            interval(name,field,s[field])
    for name,s in diff.groupby(level="condition"):
        for field in fields:
            interval(name+" minus negative",field,s[field])
    pd.DataFrame(stats).to_csv(out/"seed_summary.csv",index=False)



if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--archive",type=Path,default=Path("build/tmaze-geodesic"))
    args=parser.parse_args()
    run(args.out,args.archive)
