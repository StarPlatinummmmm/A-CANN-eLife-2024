"""Figures from the retained Fig. 2 trajectories and point tables."""
import json
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

plt.rcParams.update({"font.size":8,"axes.titlesize":8,"axes.labelsize":8,"legend.fontsize":8,
                     "xtick.labelsize":8,"ytick.labelsize":8,"svg.fonttype":"none",
                     "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.65})
STATES=["smooth","oscillatory","traveling","unconverged","unclassified","silent"]
COLORS=["#8fbdd1","#f5bd66","#555577","#d94c41","#bfa7b6","#eeeeee"]


def layout(rows,cols,height,right=.97):
    fig,axes=plt.subplots(rows,cols,squeeze=False,figsize=(210/25.4,height/25.4))
    fig.subplots_adjust(left=.10,right=right,top=.91,bottom=.19 if rows==1 else .105,
                        wspace=.40,hspace=.65)
    for i,ax in enumerate(axes.flat):
        pos=ax.get_position()
        fig.text(pos.x0-.070,pos.y1+.015,chr(ord('a')+i),size=10,weight="bold")
    return fig,axes


def save(fig,path):
    for ext in ("svg","pdf","png"):
        fig.savefig(path.with_suffix("."+ext),dpi=180)
    plt.close(fig)


def phase_map(out, grid=None):
    out.mkdir(parents=True, exist_ok=True)
    table=pd.read_csv(grid or out/"measured/grid.csv.gz")
    am=table.pivot(index="alpha",columns="m",values="state")
    ai,mi=am.index.to_numpy(),am.columns.to_numpy()
    state=am.apply(lambda col:col.map(STATES.index)).to_numpy()
    freq=table.pivot(index="alpha",columns="m",values="frequency_hz").to_numpy()
    margin=table.pivot(index="alpha",columns="m",values="A85_margin_rad2").to_numpy()
    fig,axes=layout(1,2,87)
    fig.subplots_adjust(bottom=.29)
    left,right=axes[0]
    left.pcolormesh(mi,ai,state,cmap=ListedColormap(COLORS),norm=BoundaryNorm(
        np.arange(-.5,len(STATES)+.5),len(STATES)),shading="nearest",rasterized=True)
    left.contour(mi,ai,margin,levels=[0],colors="white",linewidths=1.4)
    left.plot([],[],color="#555555",lw=1,label="Eq. A85 boundary")
    left.set_title("Tracking state")
    odd=table[table.state=="unconverged"]
    left.scatter(odd.m,odd.alpha,s=14,facecolors="none",edgecolors="#bf2222",linewidths=.8)
    handles=[Patch(color=COLORS[i],label=s.capitalize()) for i,s in enumerate(STATES) if s in set(table.state)]
    handles.append(plt.Line2D([],[],color="#777777",label="Eq. A85 boundary"))
    fig.legend(handles=handles,loc="lower center",ncol=len(handles),frameon=False)
    right.set_facecolor("#f0f1f3")
    im=right.pcolormesh(mi,ai,freq,cmap="viridis",shading="nearest",rasterized=True)
    p=right.get_position()
    right.set_position([p.x0,p.y0,p.width-.044,p.height])
    cax=fig.add_axes([p.x1-.027,p.y0,.010,p.height])
    fig.colorbar(im,cax=cax).set_label("Hz")
    right.set_title("Frequency in oscillatory tracking")
    for ax in axes.flat:
        ax.set(xlabel="Adaptation strength, m",ylabel="Input strength, α",
               xlim=(.895,1.805),ylim=(.0495,.1605))
    save(fig,out/"phase-map")
    # Rows increase in alpha; columns increase in m. Null denotes no assigned frequency.
    payload=dict(alpha=ai.tolist(),m=mi.tolist(),state_labels=STATES,state=state.tolist(),
                 frequency_hz=[[None if not np.isfinite(v) else round(v,4) for v in row] for row in freq])
    (out/"phase-map.json").write_text(json.dumps(payload,separators=(",",":"),allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--grid", type=Path, help="Measured primary grid table")
    args = p.parse_args()
    phase_map(args.out, args.grid)
