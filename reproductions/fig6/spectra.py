"""Fig. 6a,b speed dependence with matched time windows and leakage controls."""
import argparse
from scipy.signal import windows, find_peaks
from scipy.fft import rfft, rfftfreq, next_fast_len
from common import (
    DT, FIELD, GAIN_HZ, GRID, HERE, PROBE,
    Path, Trace, WIDTH, find_peaks, np, table,
    wrap
)
from linear_experiments import record, PROMINENCE_RAD
from robust_phase import GROUPS, SPEEDS, BAND, spectrum
from figure4_backend import classify

def periodogram(signal,taper):
    # Remove the weighted mean to keep windowed DC at zero.
    w=windows.hann(len(signal),sym=False) if taper=='hann' else np.ones(len(signal))
    signal=w*(signal-np.average(signal,weights=w))
    n=next_fast_len(len(w)*16)
    f=rfftfreq(n,DT/1000)
    keep=(f>=BAND[0])&(f<=BAND[1])
    power=abs(rfft(signal,n))[keep]**2
    return f[keep],power/max(power.max(),np.finfo(float).tiny)

def strongest(f,p):
    peaks,props=find_peaks(p,prominence=.03)
    # Fixed 3% peak prominence; preserve weaker local maxima in spectral arrays.
    ix=peaks[np.argsort(-p[peaks])[:2]]
    return [(f[i],p[i]) for i in ix]

def audit(t, group, speed):
    near=np.argmin(abs(wrap(t.cue-GRID[PROBE])))
    limits=[('lap',np.ones(len(t.ms),bool)),('field',abs(wrap(t.cue-GRID[PROBE]))<=FIELD),
            ('1200ms',slice(near-round(600/DT),near+round(600/DT)))]
    tr=find_peaks(-t.displacement,prominence=PROMINENCE_RAD)[0]
    phases=np.concatenate([np.arange(w)*360/w for w in np.diff(tr)])
    label=classify(t.probe[tr[0]:tr[-1],None]*GAIN_HZ,phases)[0]
    rows,arrays=[],{}
    for extent,mask in limits:
        for taper in ('boxcar','hann'):
            s=t.ms[mask]/1000
            f,pop=periodogram(t.displacement[mask],taper)
            _,cell=periodogram(t.probe[mask],taper)
            if extent=='lap' and taper=='boxcar':
                oldf,oldp,_=spectrum(t.probe)
                np.testing.assert_allclose(cell,oldp,atol=1e-12)
            tops=strongest(f,cell)
            base=strongest(f,pop)[0][0]
            res=1/(len(s)*DT/1000)
            # One carrier confined to the same field tests window sidelobes.
            envelope=np.exp(-wrap(t.cue[mask]-GRID[PROBE])**2/(2*WIDTH**2))
            _,null=periodogram(envelope*(1+np.cos(2*np.pi*base*s)),taper)
            nulltops=strongest(f,null)
            arrays[f'{extent}_{taper}']=np.vstack([f,pop,cell,null])
            row=dict(group=group,m=GROUPS[group][0],speed_m_s=speed,speed_rad_ms=speed/1000,
                     probe_class=label,window=extent,taper=taper,n=len(s),resolution_hz=res,
                     bump_hz=base,cell_hz=tops[0][0] if tops else None,second_hz=tops[1][0] if len(tops)>1 else None,
                     gap_hz=tops[0][0]-base if tops else None,
                     null_second_power=nulltops[1][1] if len(nulltops)>1 else 0)
            if len(tops)>1:
                low,high=sorted(tops)
                row.update(low_gap=low[0]-base,high_gap=high[0]-base,second_power=tops[1][1],
                           straddle=low[0]<base<high[0],separation_hz=high[0]-low[0],
                           harmonic=abs(high[0]-2*low[0])<=res,
                           exceeds_null=tops[1][1]>row['null_second_power'])
            rows.append(row)
    return rows,arrays

def run(out, signals_only=False):
    import pandas as pd
    dest=out/'spectra'
    dest.mkdir(parents=True,exist_ok=True)
    rows=[]
    for speed in SPEEDS:
        for group,(m,_) in GROUPS.items():
            signal_path=dest/f'{group}-{speed:.1f}-signals.npz'
            if signals_only:
                with np.load(signal_path) as saved:
                    cue=saved['cue']
                    t=Trace((np.arange(len(cue))+1)*DT,cue,saved['displacement'],None,saved['probe'],None,None)
            else:
                t=record(m,speed/1000)
            r,arrays=audit(t,group,speed)
            rows.extend(r)
            np.savez_compressed(dest/f'{group}-{speed:.1f}.npz',**arrays)
            # The retained samples permit alternative spectra without reintegration.
            if not signals_only:
                np.savez_compressed(signal_path,cue=t.cue,probe=t.probe,displacement=t.displacement)
    df=pd.DataFrame(rows)
    df['signed_resolved']=abs(df.gap_hz)>df.resolution_hz
    # Require a cross-window replication at both apodizations and a resolvable separation.
    df['pair_pass']=(df.straddle.eq(True)&df.harmonic.eq(False)&df.exceeds_null.eq(True)&
                    (df.separation_hz>df.resolution_hz)&(df.low_gap.abs()>df.resolution_hz)&
                    (df.high_gap>df.resolution_hz))
    df['pair_both_tapers']=df.groupby(['group','speed_m_s','window']).pair_pass.transform('all')
    fits=[]
    for (group,win,taper),part in df.groupby(['group','window','taper']):
        for key in ('gap_hz','low_gap','high_gap'):
            observed=part.dropna(subset=[key])
            if len(observed)<3:
                continue
            slope,intercept=np.polyfit(observed.speed_m_s,observed[key],1)
            residual=observed[key]-(intercept+slope*observed.speed_m_s)
            df.loc[observed.index,key+'_resid']=residual
            fits.append(dict(group=group,window=win,taper=taper,metric=key,n=len(observed),
                         slope=slope,intercept=intercept,rmse=np.sqrt(np.mean(residual**2)),
                         max_abs_residual=abs(residual).max()))
    df.to_csv(dest/'peaks.csv',index=False)
    table(dest/'regressions.csv',fits)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=HERE/'data')
    p.add_argument('--signals-only',action='store_true',help='Reanalyze explicitly supplied, previously recorded signals')
    a=p.parse_args()
    run(a.out,a.signals_only)
