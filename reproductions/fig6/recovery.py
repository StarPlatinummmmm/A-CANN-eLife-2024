"""Independent population-position clock for recovery with transient height outliers."""
import argparse
import pandas as pd
from common import (
    DT, GAIN_HZ, HERE, PROBE, Path, Trace,
    advance, cell_events, clock, find_peaks, new_ring, np,
    table, trace, trajectory, wrap
)
from silence import match, snapshot, restore

def center_cycles(t):
    active=np.isfinite(t.displacement)&~t.silent
    edges=np.diff(np.r_[False,active,False].astype(int))
    for a,b in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
        # Reconstruct the measured population-vector angle. No cue-derived phase.
        center=np.unwrap(wrap(t.cue[a:b]+t.displacement[a:b]))
        trough=find_peaks(-center,prominence=.1)[0]+a
        yield from zip(trough,trough[1:])

def load_trace(path):
    with np.load(path) as a:
        return Trace(*(a[k] for k in Trace._fields))

def run(data):
    dest=data/'silence'
    gates=pd.read_csv(dest/'paired-gates.csv')
    original=pd.read_csv(dest/'events.csv')
    output,points,coverage=[],[],[]
    for group,rows in gates.groupby('group'):
        ctrl=load_trace(dest/f'{group}-control.npz')
        speed=float(rows.iloc[0].speed_m_s)/1000
        cues,begin=trajectory(speed)
        net,step=new_ring(float(rows.iloc[0].m))
        advance(step,cues[:begin],output='warm')
        start_state=snapshot(net)
        cc=list(center_cycles(ctrl))
        ref=cell_events(ctrl,cc,ctrl.probe*GAIN_HZ,PROBE,.1)
        points.extend(dict(group=group,pulse_ms=0,offset_cycles=0,arm='reference',**e) for e in ref)
        for g in rows.itertuples():
            ids=dict(group=group,m=g.m,speed_m_s=g.speed_m_s,pulse_ms=g.pulse_ms,offset_cycles=g.offset_cycles)
            if not g.pulse_ms:
                tr=ctrl
            elif g.offset_cycles==0:
                tr=load_trace(dest/f'{group}-{g.pulse_ms}ms.npz')
            else:
                # Replay the deterministic, verified fork mask exactly. Half-step
                # boundaries avoid floating point ambiguity at the first/last index.
                restore(net,start_state)
                mask=(ctrl.ms>=g.onset_ms-DT/2)&(ctrl.ms<g.end_ms-DT/2)
                tr=trace(cues[begin:],advance(step,cues[begin:],mask.astype(float)),mask)
            np.testing.assert_array_equal(tr.cue,ctrl.cue)
            np.testing.assert_allclose(tr.probe[tr.ms<g.onset_ms],ctrl.probe[tr.ms<g.onset_ms],atol=1e-12,rtol=0)
            assert tr.silent.sum()==g.zero_steps
            if g.zero_steps:
                np.testing.assert_allclose(tr.ms[tr.silent][[0,-1]],[g.onset_ms,g.end_ms-DT],atol=1e-9)
                assert (tr.height[tr.silent]==0).all()
            hc=list(clock(tr))
            old=original[(original.group==group)&(original.pulse_ms==g.pulse_ms)&(original.offset_cycles==g.offset_cycles)&(original.arm=='pulse')]
            replay=cell_events(tr,hc,tr.probe*GAIN_HZ,PROBE,.1)
            for key in ('time_ms','position','phase','peak_hz'):
                np.testing.assert_allclose(old[key],[e[key] for e in replay],atol=1e-9,rtol=0)
            cy=list(center_cycles(tr))
            bounds=[(tr.ms[a],tr.ms[b]) for a,b in cy]
            obs=cell_events(tr,cy,tr.probe*GAIN_HZ,PROBE,.1)
            first_active=tr.ms[(tr.ms>=g.end_ms-1e-8)&(tr.height>0)][0]
            coverage.append(dict(**ids,height_cycles_after=sum(tr.ms[a]>=g.end_ms for a,b in hc),
                                 decoded_cycles_after=sum(t0>=g.end_ms for t0,t1 in bounds),
                                 first_active_delay_ms=max(0,first_active-g.end_ms)))
            points.extend(dict(**ids,arm='pulse',**e) for e in obs)
            for branch in ('forward','reverse'):
                output.append(dict(**ids,**match(ref,obs,bounds,g.onset_ms,g.end_ms,branch)))
    table(dest/'decoded-first-cycle.csv',output)
    table(dest/'decoded-events.csv',points)
    table(dest/'clock-coverage.csv',coverage)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=HERE/'data')
    run(p.parse_args().data)
