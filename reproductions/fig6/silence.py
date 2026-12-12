"""Fork identical 512-cell states and measure first-cycle phase recovery."""
import argparse
import hashlib
from scipy.signal import find_peaks
from common import (
    DT, GAIN_HZ, GRID, HERE, PROBE, Path,
    advance, cell_events, clock, find_peaks, new_ring, np,
    save_trace, table, trace, trajectory, wrap
)
from robust_phase import GROUPS, DURATIONS

def snapshot(net):
    return tuple(np.array(var.value) for var in (net.u,net.v,net.r,net.active))

def restore(net,state):
    import brainpy.math as bm
    for var,value in zip((net.u,net.v,net.r,net.active),state):
        var.value=bm.asarray(value)

def match(ref,obs,cycles,start,end,branch):
    before=[r for r in obs if r['branch']==branch and r['cycle_end_ms']<=start]
    later=[r for r in obs if r['branch']==branch and r['time_ms']>=end]
    cycle=next(((a,b) for a,b in cycles if a>=end),None)
    first=[r for r in later if cycle and r['cycle_start_ms']==cycle[0]]
    pre=before[-1] if before else None
    post=max(first,key=lambda r:r['peak_hz']) if first else None
    row=dict(branch=branch,n_before=len(before),n_after=len(later),first_cycle_n=len(first),
             first_cycle_start_ms=cycle[0] if cycle else None,first_cycle_end_ms=cycle[1] if cycle else None,
             first_branch_peak_delay_ms=later[0]['time_ms']-end if later else None)
    if post:
        row.update(post_position=post['position'],post_phase=post['phase'],post_delay_ms=post['time_ms']-end)
    if pre:
        row.update(pre_phase=pre['phase'],pre_position=pre['position'])
    if pre and post:
        row['frozen_error_rad']=wrap(post['phase']-pre['phase'])
    refs=sorted((r for r in ref if r['branch']==branch),key=lambda r:r['position'])
    x=[r['position'] for r in refs]
    if post and len(x)>=2 and x[0]<=post['position']<=x[-1]:
        target=np.interp(post['position'],x,np.unwrap([r['phase'] for r in refs]))
        row.update(control_phase=wrap(target),position_error_rad=wrap(post['phase']-target))
        if pre:
            row['position_wins']=abs(row['position_error_rad'])<abs(row['frozen_error_rad'])
    return row

def run(out):
    dest=out/'silence'
    dest.mkdir(exist_ok=True,parents=True)
    comparisons,gate,points=[],[],[]
    for group,(m,speed) in GROUPS.items():
        all_cues,begin=trajectory(speed/1000)
        cues=all_cues[begin:]
        net,step=new_ring(m)
        advance(step,all_cues[:begin],output='warm')
        baseline=snapshot(net)
        base=advance(step,cues)
        ctrl=trace(cues,base)
        save_trace(dest/f'{group}-control.npz',ctrl)
        control_cycles=list(clock(ctrl))
        period=np.median([ctrl.ms[b]-ctrl.ms[a] for a,b in control_cycles])
        ref=cell_events(ctrl,control_cycles,ctrl.probe*GAIN_HZ,PROBE,.1)
        points.extend(dict(group=group,pulse_ms=0,offset_cycles=0,arm='reference',**r) for r in ref)
        center=ctrl.ms[np.argmin(abs(wrap(cues-GRID[PROBE])))]
        for duration in (0,*DURATIONS):
            for offset in ((0.,) if duration==0 else (-.3,0.,.3)):
                ids=dict(group=group,m=m,speed_m_s=speed,pulse_ms=duration,offset_cycles=offset)
                start=np.searchsorted(ctrl.ms,center-duration/2+offset*period)
                n=int(np.rint(duration/DT))
                end=start+n
                restore(net,baseline)
                prefix=advance(step,cues[:start])
                fork=snapshot(net)
                # Both arms explicitly branch from these arrays at the same step.
                digest=hashlib.sha256(b''.join(a.tobytes() for a in fork)).hexdigest()
                tail=advance(step,cues[start:])
                restore(net,fork)
                for a,b in zip(snapshot(net),fork):
                    np.testing.assert_array_equal(a,b)
                off=np.zeros(len(tail)); off[:n]=1
                pert=advance(step,cues[start:],off)
                control_diff=np.max(abs(np.vstack([prefix,tail])-base))
                np.testing.assert_allclose(np.vstack([prefix,tail]),base,atol=1e-12,rtol=0)
                tr=trace(cues,np.vstack([prefix,pert]),np.r_[np.zeros(start),off])
                if not duration:
                    np.testing.assert_array_equal(tail,pert)
                else:
                    assert np.all(tr.height[start:end]==0) and np.all(tr.probe[start:end]==0)
                cycles=list(clock(tr))
                obs=cell_events(tr,cycles,tr.probe*GAIN_HZ,PROBE,.1)
                bounds=[(tr.ms[a],tr.ms[b]) for a,b in cycles]
                points.extend(dict(**ids,arm='pulse',**r) for r in obs)
                for branch in ('forward','reverse'):
                    row=match(ref,obs,bounds,tr.ms[start],tr.ms[end],branch)
                    comparisons.append(dict(**ids,**row))
                all_peaks=find_peaks(tr.probe,height=.1*ctrl.probe.max())[0]
                after=all_peaks[all_peaks>=end]
                gate.append(dict(**ids,state_sha256=digest,onset_ms=tr.ms[start],end_ms=tr.ms[end],
                    actual_ms=n*DT,zero_steps=n,control_max_error=control_diff,
                    gated_max_raw=tr.height[start:end].max() if n else None,
                    cue_advance_rad=wrap(cues[end]-cues[start]),pre_V=tr.adaptation[start-1],
                    release_V=tr.adaptation[end-1],first_network_activity_ms=(tr.ms[end:][tr.height[end:]>0][0]-tr.ms[end]
                        if (tr.height[end:]>0).any() else None),
                    first_probe_peak_ms=tr.ms[after[0]]-tr.ms[end] if len(after) else None))
                if not offset and duration:
                    save_trace(dest/f'{group}-{duration}ms.npz',tr)
        print(group,'paired arms complete',flush=True)
    table(dest/'first-cycle.csv',comparisons)
    table(dest/'paired-gates.csv',gate)
    table(dest/'events.csv',points)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=HERE/'data')
    run(p.parse_args().out)
