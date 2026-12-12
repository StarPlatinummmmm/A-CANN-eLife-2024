"""Fig. 6 main result panels and duration controls."""
import argparse
import pandas as pd
import numpy as np
from common import Path,HERE
from figures import plate,legend,finish,BLUE,RED,GRAY,GREEN

def phase_view(ax,events,gate,title,span):
    group,duration=gate.group,gate.pulse_ms
    ref=events.query('group==@group and arm=="reference"')
    pulse=events.query('group==@group and pulse_ms==@duration and offset_cycles==0 and arm=="pulse"')
    ax.axvspan(0,gate.actual_ms,color='.90')
    for branch,col in [('forward',BLUE),('reverse',RED)]:
        for frame,style in [(ref,'-'),(pulse,'o')]:
            sub=frame[frame.branch==branch].sort_values('time_ms')
            x=sub.time_ms.to_numpy()-gate.onset_ms
            y=np.rad2deg(sub.phase.to_numpy())
            if style=='-' and len(y)>1:
                y[1:][abs(np.diff(y))>180]=np.nan
            ax.plot(x,y,style,color=col,ms=2.4,lw=1)
    ax.set(title=title,xlabel='Time from onset (ms)',ylabel='Phase (°)',xlim=span,ylim=(-10,370),yticks=[0,180,360])

def render(data,dest):
    dest.mkdir(parents=True,exist_ok=True)
    peaks=pd.read_csv(data/'spectra/peaks.csv')
    events=pd.read_csv(data/'silence/decoded-events.csv')
    gates=pd.read_csv(data/'silence/paired-gates.csv')
    fig,axs=plate(3,2,7.2)
    for i,grp in enumerate(['uni','bi']):
        spec=np.load(data/'spectra'/f'{grp}-1.0.npz')['lap_boxcar']
        a,b=axs[i]
        a.plot(spec[0],spec[1],color=GRAY,label='Bump')
        a.plot(spec[0],spec[2],color=BLUE,label='Cell 255')
        a.set(title=('Unimodal' if i==0 else 'Bimodal')+' spectrum at 1 m/s',xlabel='Frequency (Hz)',ylabel='Normalized power',xlim=(7,14))
        legend(a)
        q=peaks.query('group==@grp and window=="lap" and taper=="boxcar"')
        b.fill_between(q.speed_m_s,-q.resolution_hz,q.resolution_hz,color='.90')
        for key,color in ([('gap_hz',BLUE)] if i==0 else [('low_gap',RED),('high_gap',BLUE)]):
            fit=np.polyfit(q.speed_m_s,q[key],1)
            b.plot(q.speed_m_s,np.polyval(fit,q.speed_m_s),ls='--',color=color)
            b.scatter(q.speed_m_s,q[key],s=10,color=color)
        b.axhline(0,color=GRAY,lw=.6)
        b.set(title='Speed dependence',xlabel='Speed (m/s)',ylabel='Cell − bump (Hz)')
    for ax,grp in zip(axs[2],['uni','bi']):
        gate=gates.query('group==@grp and pulse_ms==100 and offset_cycles==0').iloc[0]
        phase_view(ax,events,gate,('Unimodal' if grp=='uni' else 'Bimodal')+' phase after 100 ms',(-600,700))
    finish(fig,dest,'E2-Fig6')
    fig,axs=plate(2,2,5.25)
    for i,dur in enumerate([60,275]):
        for j,grp in enumerate(['uni','bi']):
            gate=gates.query('group==@grp and pulse_ms==@dur and offset_cycles==0').iloc[0]
            phase_view(axs[i,j],events,gate,('Unimodal' if j==0 else 'Bimodal')+f' setting, {dur} ms',(-600,900))
    finish(fig,dest,'E2-Appendix4-5')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=HERE/'data')
    p.add_argument('--out',type=Path,default=HERE/'figures')
    a=p.parse_args()
    render(a.data,a.out)
