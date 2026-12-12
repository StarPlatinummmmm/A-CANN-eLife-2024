"""Plot the free bump, tracking trajectories and domains of the analytical predictions."""
from pathlib import Path
import argparse
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from figures import layout,save

BLUE="#1d6284"
GOLD="#ac570e"


def plot_examples(out):
    runs=np.load(out/"examples.npz")
    intrinsic=pd.read_csv(out/"intrinsic.csv")
    fig,axes=layout(2,2,132,right=.88)
    for ax,name,title in zip(axes[0],("smooth","travel"),
                             ("Smooth tracking · sustained cue","Traveling wave · cue switched off at 100 ms")):
        image=runs[name+"_fields"]
        first=4.65
        last=first+.003*(len(image)-1)
        im=ax.imshow(image.T,extent=[first-.0015,last+.0015,-np.pi,np.pi],origin="lower",
                  aspect="auto",interpolation="nearest",cmap="magma",vmin=0,
                  vmax=max(runs["smooth_fields"].max(),runs["travel_fields"].max()))
        if name=="travel":
            pos=ax.get_position()
            bar=fig.colorbar(im,cax=fig.add_axes([.895,pos.y0,.01,pos.height]),
                             ticks=[0,.001,.002])
            bar.ax.set_yticklabels(["0","1","2"])
            bar.set_label("Raw rate (×10⁻³)")
        track=runs[name]
        tt=np.arange(1,len(track)+1)*.003
        if name=="smooth":
            ax.plot(tt,track[:,0],color="white",lw=.8,label="Cue")
            ax.legend(loc="upper left",frameon=False,labelcolor="white")
        ax.set(xlim=(first,last),title=title,xlabel="Time (s)",ylabel="Cell position (rad)")
    ax=axes[1,0]
    ax.plot(intrinsic.m,intrinsic.theory_rad_s,c=GOLD,label="Intrinsic-speed formula")
    ax.plot(intrinsic.m,abs(intrinsic.speed_18_27s),".",ms=2.6,c=BLUE,label="Network (18–27 s)")
    ax.set(xlabel="Adaptation strength, m",ylabel="Speed (rad/s)",title="Free-wave speed after initialization")
    ax.legend(frameon=False)
    ax=axes[1,1]
    trace=runs["oscillatory"]
    t=np.arange(1,len(trace)+1)*.003
    delta=(trace[:,1]-trace[:,0]+np.pi)%(2*np.pi)-np.pi
    ax.plot(t,delta,c=BLUE,lw=1)
    ax.axhline(0,c="0.45",linewidth=.6)
    ax.set(xlim=(4.65,5.6),xlabel="Time (s)",ylabel="Bump minus cue (rad)",title="Oscillatory tracking · m = 3.125")
    save(fig,out/"tracking-states")


def plot_theory(out):
    grid=pd.read_csv(out/"measured/grid.csv.gz")
    slices=pd.read_csv(out/"measured/slices.csv")
    fig,axes=layout(2,3,136,right=.90)
    for col,(key,var,lab,select) in enumerate((
        ("slice-m","m","Adaptation strength, m",grid.alpha==.105),
        ("slice-alpha","alpha","Input strength, α",grid.m==1.24))):
        ax=axes[0,col]
        s=grid[select].sort_values(var)
        ax.plot(s[var],s.theory_hz,c=GOLD,lw=1,label="Eq. A84")
        ax.plot(s[var],s.frequency_hz,".",c=BLUE,ms=3,label="Simulation")
        ax.set(xlabel=lab,ylabel="Frequency (Hz)",title="Paper grid · "+("α = 0.105" if col==0 else "m = 1.24"))
        if col==0: ax.legend(frameon=False)
        ax=axes[1,col]
        s=slices[slices.group==key].sort_values(var)
        ax.plot(s[var],s.theory_hz,c=GOLD,lw=1)
        ax.plot(s[var],s.frequency_hz,".",c=BLUE,ms=2.5)
        ax.set(xlabel=lab,ylabel="Frequency (Hz)",title="Released slice · "+(
            f"α = {s.alpha.iloc[0]:.4f}" if col==0 else f"m = {s.m.iloc[0]:.3f}"))
    s=grid[grid.state=="oscillatory"]
    ax=axes[0,2]
    ax.scatter(s.span_rad,s.frequency_error_hz,s=.7,c=BLUE,alpha=.4,rasterized=True)
    ax.axhline(0,color=GOLD,lw=.8)
    ax.set(xlabel="Bump–cue span (rad)",ylabel="Simulation − Eq. A84 (Hz)",title="All oscillatory grid points")
    ax=axes[1,2]
    err=grid.pivot(index="alpha",columns="m",values="offset_error_rad")
    im=ax.pcolormesh(err.columns,err.index,err,cmap="coolwarm",shading="nearest",vmin=-.05,vmax=.05,rasterized=True)
    ax.set(xlabel="Adaptation strength, m",ylabel="Input strength, α",title="Mean offset − Eq. A83 (rad)")
    pos=ax.get_position()
    fig.colorbar(im,cax=fig.add_axes([.915,pos.y0,.01,pos.height]),ticks=[-.05,0,.05])
    save(fig,out/"frequency-theory")
    fig,axes=layout(2,3,136)
    for ax,key,x,lab in zip(axes[0],("width","strength"),("width","m"),("Input width, b (rad)","Adaptation strength, m")):
        s=slices[slices.group==key].sort_values(x)
        ax.plot(s[x],s.author_excerpt_span_rad,"o-",ms=3,c=BLUE,label="Measured span")
        ax.plot(s[x],s.width,"--",c=GOLD,label="Input width")
        ax.set(xlabel=lab,ylabel="Sweep length (rad)",title="Appendix Fig. 1 · "+key)
        if key=="width": ax.legend(frameon=False)
    ax=axes[0,2]
    offsets=pd.read_csv(out/"measured/appendix-offset.csv")
    for ax,key,x,lab in zip([axes[0,2],*axes[1,:2]],("speed","alpha","m"),
                             ("speed","alpha","m"),("Cue speed (rad/s)","Input strength, α","Adaptation strength, m")):
        s=offsets[offsets.scan==key].sort_values(x)
        xx=s[x]*(1000 if x=="speed" else 1)
        ax.plot(xx,s.mean_offset_rad.where(s.state=="oscillatory"),".",c=BLUE,ms=3,label="Oscillatory")
        ax.plot(xx,s.theory_offset_rad,c=GOLD,label="Eq. A83")
        ax.set(xlabel=lab,ylabel="Mean offset (rad)",title="Appendix Fig. 2 · "+x)
        if x=="speed":ax.legend(frameon=False)
    ax=axes[1,2]
    b=[]
    for alpha,s in grid.groupby("alpha"):
        s=s.sort_values("m")
        # Only compare a smooth-to-oscillatory transition straddled by sampled points.
        pairs=s.state.eq("smooth").shift(fill_value=False)&s.state.eq("oscillatory")
        crossings=np.diff(np.sign(s.A85_margin_rad2))>0
        if pairs.any() and crossings.any():
            i=np.flatnonzero(crossings)[0]
            pred=np.interp(0,s.A85_margin_rad2.iloc[i:i+2],s.m.iloc[i:i+2])
            b.append((alpha,s.loc[pairs,"m"].iloc[0]-.005,pred))
    b=pd.DataFrame(b,columns=["alpha","measured_midpoint_m","A85_m"])
    b.to_csv(out/"A85-boundary.csv",index=False)
    ax.plot(b.alpha,b.measured_midpoint_m,c=BLUE,label="Transition midpoint")
    ax.plot(b.alpha,b.A85_m,c=GOLD,label="Eq. A85")
    ax.set(xlabel="Input strength, α",ylabel="Adaptation strength, m",title="Smooth-to-oscillatory boundary")
    ax.legend(frameon=False)
    save(fig,out/"appendix-1-2")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    plot_theory(args.out)
    plot_examples(args.out)
