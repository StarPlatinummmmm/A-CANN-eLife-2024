"""Joint forward and reverse bump heights and cell-mode counts, eLife Fig. 4."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from figure4_backend import TAU, TAU_V, WIDTH, CELLS, classify
from linear_experiments import record,means_by_direction,events,PROMINENCE_RAD

# Methods values, exact MATLAB and Python choices, and the Appendix 1 uni setting.
ANCHORS = (3.02,145/48,150/48,151.2/48,152.5/48,3.23)
SPEEDS = (WIDTH/TAU_V*.5, .0015, WIDTH/TAU_V*.55)


def summarize(t,rates):
    rows=events(t)
    values=means_by_direction(t.displacement,t.height)
    troughs=find_peaks(-t.displacement,prominence=PROMINENCE_RAD)[0]
    modes=None
    if len(troughs)>=2:
        phase=np.concatenate([np.arange(n)*360/n for n in np.diff(troughs)])
        modes=classify(rates[troughs[0]:troughs[-1]],phase)
    values.update(cycles=max(0,len(troughs)-1),neurons=CELLS)
    for i,k in enumerate(('other','unimodal','bimodal')):
        values[k]=None if modes is None else int(np.sum(modes==i))
    for label in ('forward','reverse'):
        peaks=[e['peak_hz'] for e in rows if e['branch']==label]
        values[label+'_peaks']=len(peaks)
        values[label+'_peak_hz']=float(np.mean(peaks)) if peaks else None
    return values


def main(out, full):
    out.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(2,len(SPEEDS),figsize=(10,5),layout="constrained",squeeze=False)
    for col,speed in enumerate(SPEEDS):
        ms=np.unique(np.r_[ANCHORS,np.linspace(145,155,55)/48] if full and col==2 else ANCHORS)
        rows=[]
        for m in ms:
            path=out/f"v{speed:.10f}-m{m:.10f}.json"
            t,rates=record(m,speed,keep_rates=True)
            row=dict(m=m,mbar=m*TAU_V/TAU,speed=speed,**summarize(t,rates))
            del rates
            path.write_text(json.dumps(row,indent=2,allow_nan=False)+"\n")
            rows.append(row)
        for i,keys in enumerate((('forward','reverse'),('unimodal','bimodal','other'))):
            for k in keys:
                ax[i,col].plot(ms,[r[k] for r in rows],'.-',label=k)
            ax[i,col].set_xlabel('Adaptation m')
        ax[0,col].set_title(f'{speed:.6f} model units/ms')
    ax[0,0].set_ylabel('Mean bump height')
    ax[1,0].set_ylabel('Cells / 512')
    for a in ax[:,0]:
        a.legend(fontsize=8)
    fig.savefig(out/'figure4c.pdf')
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--full',action='store_true',help='Also run the 55 values in fig4c.m')
    a=p.parse_args()
    main(a.out,a.full)
