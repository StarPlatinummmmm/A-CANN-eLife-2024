"""Render paper-width simulation plates from the delivered tables and traces."""
import argparse
import string
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import HERE, Path, GAIN_HZ

BLUE='#13558a'
RED='#b34739'
GREEN='#177568'
GRAY='#66717a'
COLORS=[BLUE,RED,GREEN,'#8a63a4','#766139']
plt.rcParams.update({'font.size':8,'axes.titlesize':8,'axes.labelsize':8,'legend.fontsize':8,
 'xtick.labelsize':8,'ytick.labelsize':8,'axes.spines.top':False,'axes.spines.right':False,
 'axes.linewidth':.65,'lines.linewidth':1.1,'legend.frameon':False,'pdf.fonttype':42,
 'axes.titlelocation':'left','axes.titlepad':5,'xtick.major.size':3,'ytick.major.size':3})

def plate(rows,cols,height):
    fig,axes=plt.subplots(rows,cols,figsize=(210/25.4,height),squeeze=False)
    fig.subplots_adjust(left=.10 if cols<3 else .09,right=.98,bottom=.10 if rows==2 else .08,
                        top=.94,hspace=.88 if rows==3 else .72,wspace=.40 if cols<3 else .50)
    for i,ax in enumerate(axes.flat):
        pos=ax.get_position()
        fig.text(pos.x0-.071,pos.y1+.007,string.ascii_uppercase[i],weight='bold',fontsize=10)
    return fig,axes

def finish(fig,dest,name):
    fig.savefig(dest/(name+'.pdf'),dpi=240,metadata={'CreationDate':None})
    plt.close(fig)

def legend(ax,**kwargs):
    ax.legend(handlelength=1.3,labelspacing=.25,borderpad=.15,**kwargs)

def spectra(data,dest):
    peaks=pd.read_csv(data/'spectra/peaks.csv')
    fig,axs=plate(3,2,7.35)
    for j,group in enumerate(['uni','bi']):
        name='Unimodal setting' if j==0 else 'Bimodal setting'
        spec=np.load(data/'spectra'/f'{group}-1.0.npz')['lap_boxcar']
        a,b,c=axs[:,j]
        for y,color,label in [(spec[1],GRAY,'Bump'),(spec[2],BLUE,'Cell 255')]:
            a.plot(spec[0],y,color=color,label=label)
        a.set(title=name+' at 1 m/s',xlabel='Frequency (Hz)',ylabel='Normalized power',xlim=(6,14))
        legend(a)
        q=peaks.query('group==@group and window=="lap" and taper=="boxcar"')
        b.plot(q.speed_m_s,q.bump_hz,'.-',color=GRAY,label='Bump')
        b.plot(q.speed_m_s,q.cell_hz,'.-',color=BLUE,label='Strongest cell peak')
        if j: b.plot(q.speed_m_s,q.second_hz,'.',color=RED,label='Second cell peak')
        b.set(title='Raw peak frequencies',xlabel='Speed (m/s)',ylabel='Frequency (Hz)')
        legend(b)
        c.fill_between(q.speed_m_s,-q.resolution_hz,q.resolution_hz,color='.9',label='±1 full-lap bin')
        for metric,color,label in ([('gap_hz',BLUE,'Strongest')] if not j else [('low_gap',RED,'Lower'),('high_gap',BLUE,'Upper')]):
            c.plot(q.speed_m_s,q[metric],'.-',color=color,label=label)
        force=peaks.query('group==@group and window=="1200ms" and taper=="hann"')
        c.plot(force.speed_m_s,force.gap_hz,':',color=GREEN,label='1200 ms, strongest')
        c.axhline(0,lw=.5,color=GRAY)
        c.set(title='Offset from the bump peak',xlabel='Speed (m/s)',ylabel='Cell − bump (Hz)')
        legend(c,ncol=2)
    finish(fig,dest,'E2-spectra')

def recovery(data,dest):
    paired=pd.read_csv(data/'silence/decoded-first-cycle.csv')
    events=pd.read_csv(data/'silence/decoded-events.csv')
    gates=pd.read_csv(data/'silence/paired-gates.csv')
    fig,axs=plate(3,2,7.3)
    for j,group in enumerate(['uni','bi']):
        pulse=np.load(data/'silence'/f'{group}-100ms.npz')
        ctrl=np.load(data/'silence'/f'{group}-control.npz')
        gate=gates.query('group==@group and pulse_ms==100 and offset_cycles==0').iloc[0]
        a,b,c=axs[:,j]
        for tr,style,color,label in [(ctrl,'-',GRAY,'Control'),(pulse,'-',BLUE,'Pulse')]:
            a.plot(tr['ms']-gate.onset_ms,tr['probe']*GAIN_HZ,style,color=color,label=label)
        a.axvspan(0,gate.actual_ms,color='.9',zorder=0)
        a.set(xlim=(-200,400),title=('Unimodal' if j==0 else 'Bimodal')+' setting, 100 ms gate',xlabel='Time from onset (ms)',ylabel='Cell 255 rate (Hz)')
        legend(a)
        for branch,color in [('forward',BLUE),('reverse',RED)]:
            ref=events.query('group==@group and arm=="reference" and branch==@branch').sort_values('position')
            obs=events.query('group==@group and pulse_ms==100 and offset_cycles==0 and branch==@branch and arm=="pulse"')
            degrees=np.rad2deg(ref.phase.to_numpy())
            degrees[1:][abs(np.diff(degrees))>180]=np.nan
            b.plot(ref.position,degrees,color=color,lw=1,label=branch.title())
            b.scatter(obs.position,np.rad2deg(obs.phase),s=9,color=color)
        b.set(title='Population-position clock',xlabel='Position from cell 255 (rad)',ylabel='Phase (°)')
        legend(b)
        for branch,marker in [('forward','o'),('reverse','^')]:
            q=paired.query('group==@group and pulse_ms>0 and branch==@branch and offset_cycles==0')
            for key,color,label in [('position_error_rad',BLUE,'Position'),('frozen_error_rad',RED,'Frozen')]:
                c.plot(q.pulse_ms,np.rad2deg(abs(q[key])),marker+'-',ms=3,color=color,
                       label=label+' '+branch[:3] if j or branch=='forward' else None)
        c.set(title='First complete recovery cycle',xlabel='Requested silence (ms)',ylabel='Absolute error (°)')
        legend(c,ncol=2)
    finish(fig,dest,'E2-silencing')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=HERE/'data')
    p.add_argument('--out',type=Path,default=HERE/'figures')
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    for draw in (spectra,recovery):
        draw(a.data,a.out)
