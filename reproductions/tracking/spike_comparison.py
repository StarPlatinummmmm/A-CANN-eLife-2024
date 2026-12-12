"""Draw the source-backed single-cell comparison using one set of axis and type styles."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d


def draw(spike_file, experimental_panel, output):
    with np.load(spike_file) as data:
        bin_width = int(data["bin_deg"])
        groups = []
        for name in ("uni0","uni1","bi0","bi1"):
            phase, pos, hist = (data[name+suffix] for suffix in ("_phase","_pos","_hist"))
            assert np.array_equal(hist,np.histogram(phase,np.arange(0,361,bin_width))[0])
            inside = np.abs(pos)<=1
            phase, pos = phase[inside], pos[inside]
            h=np.histogram2d(phase,pos,bins=(72,50),range=((0,360),(-1,1)))[0]
            h=gaussian_filter(h,(2,1),mode=("wrap","nearest"))
            groups.append((pos,phase,hist,data[name+"_expected"],h/h.sum()))
    vmax=max(g[-1].max() for g in groups)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":13,"axes.labelsize":14,
                         "xtick.labelsize":12,"ytick.labelsize":12,"axes.linewidth":1.2,"text.color":"#223734",
                         "axes.labelcolor":"#223734","xtick.color":"#223734","ytick.color":"#223734"})
    fig=plt.figure(figsize=(16,8), facecolor="white")
    if experimental_panel is not None:
        original=Image.open(experimental_panel).convert("RGB")
        assert original.size==(970,612)
    # Source pixel bounds of the four plots in each row of Wang Fig. 3A.
    # Remove printed lettering outside the data rectangles, then typeset both sides together.
    histogram_bounds=[(95,261),(319,484),(545,712),(765,933)]
    position_bounds=[(96,263),(317,483),(546,712),(766,933)]
    experimental_limits=[100,180,60,120]
    for side,origin in enumerate((.060,.555) if experimental_panel is not None else (.060,)):
        fig.text(origin,.938,["Simulation","Experiments"][side],fontsize=23,weight="bold",
                 color=["#09695e","#a24730"][side])
        fig.text(origin,.895,["eLife Fig. 4 model · Poisson-sampled spikes",
                               "Wang et al. · Science 2020 · Fig. 3A"][side],fontsize=14)
        fig.add_artist(plt.Line2D([origin,origin+.412],[.873,.873],lw=1,color="#9caba7",transform=fig.transFigure))
        width=.080
        offsets=[0,.101,.221,.322]
        for j,group in enumerate(("Unimodal Cells","Bimodal Cells")):
            fig.text(origin+offsets[2*j]+.0905,.828,group,ha="center",fontsize=15,weight="bold")
        for j,dx in enumerate(offsets):
            x=origin+dx
            hist_ax=fig.add_axes([x,.612,width,.183])
            raster=fig.add_axes([x,.356,width,.158])
            heat=fig.add_axes([x,.18,width,.158])
            if side==0:
                pos,phase,hist,expected,density=groups[j]
                xbins=np.arange(0,720,bin_width)+bin_width/2
                hist_ax.bar(xbins,np.tile(hist,2),width=.94*bin_width,color="#191919",linewidth=0)
                smooth=gaussian_filter1d(expected,1.5,mode="wrap")
                hist_ax.plot(xbins,np.tile(smooth,2),color="#ba3331",lw=2.4)
                cap=int(10*np.ceil(hist.max()/10))
                for shift in (0,360):
                    raster.scatter(pos,phase+shift,s=.7,color="#212121",alpha=.42,linewidth=0,rasterized=True)
                heat.imshow(np.tile(density,(2,1)),origin="lower",extent=(-1,1,0,720),
                            aspect="auto",cmap="turbo",vmin=0,vmax=vmax,interpolation="bilinear")
            else:
                cap=experimental_limits[j]
                xl,xr=histogram_bounds[j]
                hist_ax.imshow(original.crop((xl,56,xr,182)),extent=(0,720,0,cap),aspect="auto")
                xl,xr=position_bounds[j]
                raster.imshow(original.crop((xl,256,xr,380)),extent=(-1,1,0,720),aspect="auto")
                heat.imshow(original.crop((xl,397,xr,520)),extent=(-1,1,0,720),aspect="auto")
            hist_ax.set(xlim=(0,720),ylim=(0,cap),xticks=[0,720],yticks=[0,cap])
            for ax in (heat,raster):
                ax.set(xlim=(-1,1),ylim=(0,720),yticks=[0,720],xticks=[-1,0,1])
                if j: ax.tick_params(labelleft=False)
            for ax in (hist_ax,heat):
                labels=ax.get_xticklabels()
                labels[0].set_ha("left")
                labels[-1].set_ha("right")
            raster.tick_params(labelbottom=False,bottom=False)
            if j==0:
                hist_ax.set_ylabel("Spike count")
            for ax in (hist_ax,raster,heat):
                ax.tick_params(length=2.8,pad=2)
        fig.text(origin+.204,.548,"Theta phase (°)",ha="center",fontsize=14)
        fig.text(origin-.039,.346,"Theta phase (°)",rotation=90,va="center",ha="center",fontsize=14)
        fig.text(origin+.204,.112,"Normalized position in place field",ha="center",fontsize=14)
        color_ax=fig.add_axes([origin+.218,.052,.11,.014])
        if side==0:
            fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0,vmax),cmap="turbo"),cax=color_ax,
                         orientation="horizontal",ticks=[0,vmax],format=lambda x,_:f"{x:.3f}" if x else "0")
        else:
            # Original Wang et al. probability palette and endpoints from panel A.
            gradient=np.asarray(original.crop((278,444,280,504)))[::-1].mean(axis=1).astype('uint8')
            color_ax.imshow(gradient[None,:,:],aspect="auto",extent=[0,.004,0,1])
            color_ax.set(yticks=[],xticks=[0,.004],xticklabels=["0","0.004"])
        color_ax.tick_params(labelsize=9,length=2,pad=1)
        fig.text(origin+.205,.058,"Probability",ha="right",va="center",fontsize=12)
    crop = "tight" if experimental_panel is None else None
    fig.savefig(output,bbox_inches=crop,dpi=215,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("spikes","experiment","out"):p.add_argument(arg,type=Path,nargs="?" if arg == "experiment" else None)
    a=p.parse_args()
    draw(a.spikes,a.experiment,a.out)
