"""Draw Fig. 5 cell, population, matched intervention and distance readouts."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE,RED,TEAL="#235e8b","#b45437","#2c8067"


def draw(out):
    plt.rcParams.update({"font.size":8,"axes.titlesize":8,"axes.labelsize":8,"legend.fontsize":8,
                         "xtick.labelsize":8,"ytick.labelsize":8,"axes.linewidth":.65,
                         "axes.spines.top":False,"axes.spines.right":False,"svg.fonttype":"none"})
    sums=pd.read_csv(out/"runs.csv")
    visits=pd.read_csv(out/"thresholds.csv")
    cycles=pd.read_csv(out/"cycles.csv")
    t,cue,x,y,left,right=np.load(out/"traces/negative-87055.npz")["samples"].T
    corr=np.load(out/"correlations/negative-87055.npz")
    fig,axs=plt.subplots(3,2,figsize=(210/25.4,178/25.4))
    fig.subplots_adjust(left=.10,right=.98,top=.95,bottom=.08,wspace=.34,hspace=.73)
    def label():
        for i,ax in enumerate(axs.flat):
            pos=ax.get_position()
            fig.text(pos.x0-.072,pos.y1+.011,chr(97+i),weight="bold",fontsize=10)
    label()
    ax=axs[0,0]
    ax.plot(t,y,c=BLUE,lw=.9)
    ax.axhline(.3,c="0.55",lw=.55,ls="--")
    ax.axhline(-.3,c="0.55",lw=.55,ls="--")
    ax.set(title="Decoded arm position",ylabel="Lateral position (rad)",xlabel="Time on Fig. 5 axis (s)")
    ax=axs[0,1]
    ax.plot(t,left,c=BLUE,lw=.8,label="Left")
    ax.plot(t,right,c=RED,lw=.8,label="Right")
    ax.set(title="Probe cells on opposite arms",ylabel="Firing rate (Hz)",xlabel="Time on Fig. 5 axis (s)")
    ax.legend(frameon=False)
    ax=axs[1,0]
    for key,col in (("LL",BLUE),("RR",TEAL),("LR",RED)):
        ax.plot(corr["lag_s"],corr[key],c=col,lw=.9,label=key)
    ax.set(title="Firing-rate correlations",ylabel="Normalized correlation",xlabel="Lag (s)")
    ax.legend(frameon=False,ncol=3)
    ax=axs[1,1]
    c=cycles[(cycles.condition=="negative")&(cycles.seed==87055)]
    for side,color in [("L",BLUE),("R",RED),("none","0.55"),("both",TEAL)]:
        cc=c[c.arm==side]
        if len(cc):ax.scatter(cc.cycle,cc.max_cue_distance,s=12,color=color,label=side)
    ax.plot(c.cycle,c.max_cue_distance,c=".6",lw=.6,zorder=0)
    ax.set(title="Sweep length across complete cycles",ylabel="Peak cue distance (rad)",xlabel="Cycle")
    ax.legend(frameon=False,ncol=3)
    ax=axs[2,0]
    names=["negative","midline","positive","half","off"]
    for seed in range(87055,87065):
        d=sums[sums.seed==seed].set_index("condition").loc[names]
        ax.plot(range(5),d.n_unique_arm,color=BLUE,marker=".",ms=3,lw=.5,alpha=.35)
    ax.set(xticks=range(5),xticklabels=["−0.02","0","+0.02","½ m","m = 0"],xlabel="Cue bias (rad) or adaptation",
           ylabel="Single-arm cycles",title="Matched traversals · 10 noise seeds")
    ax=axs[2,1]
    for key,col in (("euclidean",BLUE),("geodesic",RED)):
        d=visits[visits.condition==key]
        ax.plot(d.threshold,d.n,"o-",ms=4,lw=.9,c=col,label=key.capitalize())
    ax.set(xlabel="Arm threshold (rad)",ylabel="Arm entries",title="Distance metric · same seed and input",
           xticks=[.2,.3,.4])
    ax.legend(frameon=False)
    for ext in ("svg","png","pdf"):fig.savefig(out/("fig5-paired."+ext),dpi=180)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    draw(p.parse_args().out)
