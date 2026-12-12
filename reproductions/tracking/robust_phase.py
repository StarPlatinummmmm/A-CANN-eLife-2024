"""eLife Fig. 6 and Appendix 1 Figs. 4–5. Model coordinates are in radians."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks
from scipy.fft import rfft, rfftfreq, next_fast_len
import matplotlib.pyplot as plt
from linear_experiments import record, events, DT

# Appendix 1 Figs. 4 and 5 give these parameters for silencing.
# We also test these m values at each speed in the main panel.
GROUPS={'uni':(3.23,1.),'bi':(3.03,.3)}
SPEEDS=np.linspace(.6,1.6,11)
DURATIONS=(60,100,150,200,250,275)
# Search for local spectral maxima before comparing to the independently
# measured population frequency. Retain both peaks even if on the same side.
BAND=(4.,14.)  # Hz, excludes DC and most higher harmonics
PAD=16  # interpolate the display grid, not the independent Fourier resolution


def spectrum(data,dt=DT):
    x=np.asarray(data,dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Spectrum requires an uninterrupted trace")
    n=next_fast_len(len(x)*PAD)
    freq=rfftfreq(n,dt/1000)
    power=abs(rfft(x-x.mean(),n=n))**2
    region=(freq>=BAND[0])&(freq<=BAND[1])
    freq,power=freq[region],power[region]
    if power.max()>0:
        power/=power.max()
    peaks,props=find_peaks(power,prominence=0)
    order=np.argsort(power[peaks])[::-1]
    maxima=[{'hz':float(freq[peaks[i]]),'power':float(power[peaks[i]]),
             'prominence':float(props['prominences'][i])} for i in order[:2]]
    return freq,power,maxima


def compare(control,perturbed,begin,end):
    """Match branch and position. Never extrapolate beyond control observations."""
    results={}
    for branch in ('forward','reverse'):
        subset=[e for e in perturbed if e['branch']==branch]
        before=[e for e in subset if e['time_ms']<begin]
        after=[e for e in subset if e['time_ms']>=end]
        ref=sorted((e for e in control if e['branch']==branch),key=lambda e:e['position'])
        result={'n_before':len(before),'n_after':len(after),'n_control':len(ref)}
        if before and after:
            left,right=before[-1],after[0]
            result.update(pre=left,post=right)
            z=np.array([left['position'],right['position']])
            phase=np.array([left['phase'],right['phase']])
            x=np.array([e['position'] for e in ref])
            if len(x)>=2 and z.min()>=x[0] and z.max()<=x[-1]:
                expected=np.interp(z,x,np.unwrap([e['phase'] for e in ref]))
                residual=np.angle(np.exp(1j*(phase-expected)))
                result.update(control_change_rad=float(np.diff(expected)[0]),
                    observed_change_wrapped_rad=float(np.angle(np.exp(1j*np.diff(phase)[0]))),
                    pre_error_rad=float(residual[0]), post_error_rad=float(residual[1]))
        results[branch]=result
    return results


def run(out,scale):
    if scale<=0:
        raise ValueError('Specify positive meters per model radian')
    out.mkdir(exist_ok=True,parents=True)
    fig,axes=plt.subplots(2,2,figsize=(8,5),layout='constrained')
    phase_fig,ph=plt.subplots(len(DURATIONS),2,figsize=(8,11),layout='constrained')
    for i,(name,(m,anchor)) in enumerate(GROUPS.items()):
        results=[]
        for speed in SPEEDS:
            trial=record(m,speed/(scale*1000))
            f,theta,pop=spectrum(trial.displacement)
            _,power,cell=spectrum(trial.probe)
            gap=[pk['hz']-pop[0]['hz'] for pk in cell] if pop else []
            results.append(dict(m=m,speed_m_s=float(speed),meters_per_radian=scale,
                resolution_hz=1000/(len(trial.ms)*DT),bump=pop,cell=cell,difference_hz=gap))
            if np.isclose(speed,1.):
                axes[i,0].plot(f,theta,'k',label='Bump')
                axes[i,0].plot(f,power,color='royalblue',label='Probe')
            if gap:
                axes[i,1].plot(speed,gap[0],'o',color='crimson')
                if len(gap)>1:
                    axes[i,1].plot(speed,gap[1],'o',mfc='none',color='royalblue')
        axes[i,0].set(xlabel='Frequency (Hz)',ylabel='Normalized power',title=f'm = {m}')
        axes[i,0].legend()
        axes[i,1].axhline(0,color='k',lw=.5)
        axes[i,1].set(xlabel='Speed (m/s)',ylabel='Cell − bump (Hz)',title='Filled = strongest, open = second')
        (out/f'{name}-spectra.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
        control=record(m,anchor/(scale*1000))
        ref=events(control)
        for j,duration in enumerate(DURATIONS):
            trial=record(m,anchor/(scale*1000),silence_ms=duration)
            onset=trial.ms[trial.silent][0]
            end=trial.ms[trial.silent][-1]+DT
            np.testing.assert_array_equal(trial.cue,control.cue)
            np.testing.assert_allclose(trial.probe[trial.ms<onset],control.probe[trial.ms<onset],atol=1e-12)
            obs=events(trial)
            data=dict(m=m,speed_m_s=anchor,meters_per_radian=scale,requested_ms=duration,
                      onset_ms=onset,end_ms=end,control=ref,perturbed=obs,
                      comparison=compare(ref,obs,onset,end))
            (out/f'{name}-{duration}ms.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
            ax=ph[j,i]
            ax.axvspan(onset/1000,end/1000,color='.9')
            for branch in ('forward','reverse'):
                for series,style in [(ref,'b-'),(obs,'k.')]:
                    points=[(e['time_ms']/1000,e['phase']) for e in series if e['branch']==branch]
                    if points:
                        ax.plot(*zip(*points),style,ms=3)
            ax.set(title=f'm = {m}, {duration} ms',xlabel='Time (s)',ylabel='Phase (rad)')
    fig.savefig(out/'figure6ab.pdf')
    phase_fig.savefig(out/'figure6c-appendix4-5.pdf')
    plt.close('all')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--meters-per-radian',type=float,default=1.,help='Explicit coordinate convention for the linear track')
    args=p.parse_args()
    run(args.out,args.meters_per_radian)
