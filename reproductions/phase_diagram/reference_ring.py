"""Independent NumPy FFT trajectories and free-wave measurements (Fig. 2c-f)."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import numpy as np
import pandas as pd


def simulate(m,alpha,speed,*,duration=10000.,pulse=False,noise=False,
             sequential=False,gain=5.,origin=-5*np.pi/8,save_fields=False):
    x=np.linspace(-np.pi,np.pi,512,endpoint=False)
    m,alpha,speed=np.broadcast_arrays(np.atleast_1d(m),alpha,speed)
    u=np.zeros((len(m),len(x)))
    slow=np.zeros_like(u)
    rates=np.zeros_like(u)
    loc=np.full(len(m),origin)
    basis=np.exp(1j*x)
    distance=np.minimum(x+np.pi,np.pi-x)
    kernel=np.fft.rfft(np.exp(-distance**2/(2*.4**2))/(gain*np.sqrt(2*np.pi)*.4))
    rng=np.random.default_rng(87055)
    trace,fields=[],[]
    for step in range(1,round(duration/.3)+1):
        loc=(loc+.3*speed+np.pi)%(2*np.pi)-np.pi
        if pulse and (step-1)*.3>=100:
            drive=0.
        else:
            d=(x-loc[:,None]+np.pi)%(2*np.pi)-np.pi
            drive=alpha[:,None]*np.exp(-d**2/(4*.4**2))
            if noise:
                drive+=alpha[:,None]/5*rng.standard_normal(u.shape)
        rec=np.fft.irfft(np.fft.rfft(rates)*kernel,n=len(x))
        new=u+.1*(-u+rec-slow+drive)
        slow+=.3/144*(m[:,None]*(new if sequential else u)-slow)
        u=np.maximum(new,0)
        sq=u*u
        rates=gain*sq/(1+5*sq.sum(axis=1,keepdims=True))
        if step%10==0:
            center=np.angle((rates*basis).sum(axis=1))
            trace.append(np.column_stack([loc,center,rates.max(axis=1),rates.sum(axis=1)]))
            if save_fields and 4650<=step*.3<=5600:
                fields.append(rates[0].copy())
    return np.array(trace),np.array(fields)


def intrinsic_group(group):
    measured=[]
    pred=2*.4/144*np.sqrt(np.maximum(group-np.sqrt(group),0))
    init_speed=np.where(pred>0,pred/10,.00015)
    trace,_=simulate(group/48,.5,init_speed,pulse=True,gain=1,duration=27000)
    t=3*np.arange(1,len(trace)+1)
    for i,(mb,theory) in enumerate(zip(group,pred)):
        center=np.unwrap(trace[:,i,1])
        def slope(start,end):
            mask=(t>=start)&(t<=end)
            return np.polyfit(t[mask]/1000,center[mask],1)[0]
        measured.append(dict(mbar=mb,m=mb/48,init_speed=init_speed[i],theory_rad_s=theory*1000,
                             speed_9_18s=slope(9000,18000),speed_18_27s=slope(18000,27000),
                             peak_rate_final=trace[-1,i,2]))
    return measured


def run(out,workers=1):
    out.mkdir(parents=True,exist_ok=True)
    data={}
    for name,m,g,pulse,noise in (("smooth",0,1,False,True),("travel",.31,1,True,True),
                                   ("oscillatory",150/48,5,False,False)):
        origin=-3 if noise else -5*np.pi/8
        trace,fields=simulate(m,.19,.4/144*.55,gain=g,pulse=pulse,noise=noise,sequential=True,
                              origin=origin,save_fields=True)
        data[name]=trace[:,0]
        data[name+"_fields"]=fields.astype("float32")
    # Include all paper points, threshold neighbourhood and the full author m-bar spacing.
    mbar=np.unique(np.r_[np.arange(101)/20,2.4,4.8])
    groups=np.array_split(mbar,12)
    if workers==1:
        batches=list(map(intrinsic_group,groups))
    else:
        with ProcessPoolExecutor(workers) as pool:
            batches=list(pool.map(intrinsic_group,groups))
    pd.DataFrame([row for batch in batches for row in batch]).to_csv(out/"intrinsic.csv",index=False)
    np.savez_compressed(out/"examples.npz",**data)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--workers",type=int,default=1)
    args=p.parse_args()
    run(args.out,args.workers)
