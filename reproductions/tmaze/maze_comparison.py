"""Render four consecutive sweeps from the model beside the published Kay Fig. 4A trace."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pymupdf
from PIL import Image
from scipy.special import logsumexp
from matplotlib.colors import to_rgb

from alternation import N, WIDTH, INPUT_CORNER_COLS, ACTIVITY_CORNER_COLS, PROBE_RATE_TO_HZ, maze_mask

COLORS={"L":"#365a9a","R":"#bd4142"}


def kay_excerpt(page, box):
    # Source pixels in the existing Kay Fig. 4A overview (2.7×, PDF page 7).
    # Render the corresponding PDF region afresh, at print resolution.
    x0,y0,x1,y1=box
    rect=pymupdf.Rect((248+x0)/2.7,(259+y0)/2.7,(248+x1)/2.7,(259+y1)/2.7)
    pix=page.get_pixmap(matrix=pymupdf.Matrix(14,14),clip=rect,alpha=False)
    return Image.frombytes("RGB",(pix.width,pix.height),pix.samples)


def position_posterior(data):
    """Decode resampled model spikes on equal-spaced bins along C, R and L."""
    mask = maze_mask(INPUT_CORNER_COLS) & maze_mask(ACTIVITY_CORNER_COLS)
    rows, cols = np.where(mask)
    movie_mask = mask[rows.min():rows.max()+1, cols.min():cols.max()+1].T[::-1, ::-1]
    np.testing.assert_array_equal(movie_mask, data["mask"])
    # Regular spatial subsampling gives a reproducible ensemble. The stored
    # movie is transposed and reflected with respect to the original grid.
    keep = (rows % 4 == 0) & (cols % 4 == 0)
    cell_row, cell_col = rows[keep], cols[keep]
    rates = data["fields"][:, cols.max()-cell_col, rows.max()-cell_row] * PROBE_RATE_TO_HZ
    junction_row, junction_col = N//2-1, 3*N//4-1
    stem = np.flatnonzero(mask[junction_row] & (np.arange(N) <= junction_col))
    bar = np.flatnonzero(mask[:,junction_col])
    right = bar[bar < junction_row][::-1]
    left = bar[bar > junction_row]
    pos_row = np.r_[np.full(len(stem),junction_row),right,left]
    pos_col = np.r_[stem,np.full(len(right)+len(left),junction_col)]
    edges = np.cumsum([0,len(stem),len(right),len(left)])
    # Conditional on a spike at a candidate position, p(cell | position)
    # is proportional to its Gaussian tuning; conditioning removes common gain.
    dist2 = (cell_row[:,None]-pos_row)**2 + (cell_col[:,None]-pos_col)**2
    log_tuning = -.5*dist2*(2*np.pi/N/WIDTH)**2
    log_tuning -= logsumexp(log_tuning, axis=0)
    times = data["time"]
    dt = np.median(np.diff(times))
    counts = np.random.default_rng(87055).poisson(rates*dt)
    cumulative = np.vstack([np.zeros(len(cell_row),dtype=int), counts.cumsum(axis=0)])
    starts = np.searchsorted(times,times-.010)
    stops = np.searchsorted(times,times+.010,side="right")
    log_likelihood = (cumulative[stops]-cumulative[starts]) @ log_tuning
    posterior = np.exp(log_likelihood-logsumexp(log_likelihood,axis=1,keepdims=True))
    np.testing.assert_allclose(posterior.sum(axis=1),1)
    arm_mass = np.add.reduceat(posterior,edges[:-1],axis=1)
    arms = arm_mass[np.abs(times[:,None]-data["peaks"]).argmin(axis=0)].argmax(axis=1)
    expected = np.where(np.interp(data["peaks"], data["trace"][:,0], data["trace"][:,3]) > 0, 2, 1)
    np.testing.assert_array_equal(arms, expected)
    return posterior, edges, stem[0]


def draw(data, pdf, out):
    model_bounds = data["bounds"]
    trace = data["trace"]
    keep = (trace[:,0]>=model_bounds[0]) & (trace[:,0]<=model_bounds[-1])
    t,animal,longitudinal,lateral = trace[keep,:4].T
    elapsed = (t-model_bounds[0])*1000
    # Boundaries are successive crests in the published theta trace. The colored
    # excursions peak within these windows at overview x ≈ 430, 442, 455, 474.
    kay_x = np.array([420,436,448,464,477])
    kay_ms = (kay_x-kay_x[0])*4000/(708-295)
    sides = ["R","L","R","L"]
    experimental_centers = [430,442,455,474]
    assert all(a<p<b for a,p,b in zip(kay_x,experimental_centers,kay_x[1:]))
    model_side = np.where(np.interp(data["peaks"],t,lateral)>0,"L","R").tolist()
    fig=plt.figure(figsize=(15,5.8),facecolor="white")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":14, "axes.linewidth":1.2,"text.color":"#223734",
                         "axes.labelcolor":"#223734","xtick.color":"#223734","ytick.color":"#223734"})
    if pdf is not None:
        with pymupdf.open(pdf) as doc:
            theta=kay_excerpt(doc[6],(kay_x[0],14,kay_x[-1],50))
            decoded=kay_excerpt(doc[6],(kay_x[0],61,kay_x[-1],163))
    for side,origin in enumerate((.055,.55) if pdf is not None else (.055,)):
        fig.text(origin,.918,("Simulation","Experiments")[side],fontsize=22,weight="bold",
                 color=("#09695e","#a24730")[side])
        fig.text(origin,.86,("T-maze · eLife Fig. 5 model","W-maze · Kay et al. · Cell 2020 · Fig. 4A")[side],fontsize=14)
        fig.add_artist(plt.Line2D([origin,origin+.405],[.83,.83],color="#9caba7",lw=1,transform=fig.transFigure))
        x0,width=origin+.03,.369
        osc=fig.add_axes([x0,.59,width,.11])
        decoded_ax=fig.add_axes([x0,.19,width,.37])
        bounds=(model_bounds-model_bounds[0])*1000 if side==0 else kay_ms
        for i,(a,b,arm) in enumerate(zip(bounds,bounds[1:],model_side if side == 0 else sides)):
            fig.text(x0+width*(a+b)/(2*bounds[-1]),.748,f"{i+1} · {arm}",
                     ha="center",weight="bold",fontsize=15,color=COLORS[arm])
        if side==0:
            osc.plot(elapsed,longitudinal-animal,color="#282a2c",lw=2.5)
            osc.set_ylabel("Offset\n(rad)",fontsize=14)
            osc.set_yticks([])
            posterior, edges, first_col = position_posterior(data)
            times = (data["time"]-model_bounds[0])*1000
            midpoints = (times[1:]+times[:-1])/2
            time_edges = np.r_[0,midpoints,bounds[-1]]
            tones = ["#181818", COLORS["R"], COLORS["L"]]
            # One linear intensity scale for every arm and time bin.
            scale = posterior.max()
            for start, end, tone in zip(edges,edges[1:],tones):
                alpha = posterior[:,start:end].T / scale
                rgb = 1 - alpha[...,None]*(1-np.array(to_rgb(tone)))
                decoded_ax.pcolormesh(time_edges,np.arange(start,end+1),rgb,
                                      shading="flat",rasterized=True)
            for edge in edges[1:-1]:
                decoded_ax.axhline(edge,color="#666666",ls=(0,(8,5)),lw=1.25)
            cue_bin = (animal+np.pi)*N/(2*np.pi) - first_col + .5
            decoded_ax.plot(elapsed,cue_bin,color="#419653",lw=2.7)
            decoded_ax.set_ylim(0,edges[-1])
            decoded_ax.set_yticks((edges[:-1]+edges[1:])/2,["C","R","L"])
            print(f"Model posterior: {len(times)} frames, {edges[-1]} bins; "
                  f"one color scale from 0 to {scale:.3f} probability per bin")
            fig.text(x0,.023,f"Model posterior per position bin: white = 0, darkest = {scale:.2f}",
                     fontsize=11,color="#334548")
        else:
            osc.imshow(theta,extent=(0,bounds[-1],0,1),aspect="auto")
            osc.set(yticks=[],ylabel="LFP θ")
            decoded_ax.imshow(decoded,extent=(0,bounds[-1],0,102),aspect="auto")
            decoded_ax.set_yticks([14,42,82],["C","R","L"])
        for ax in (osc,decoded_ax):
            ax.set_xlim(bounds[0],bounds[-1])
            for x in bounds[1:-1]:
                ax.axvline(x,color="#909c9d",alpha=.65,lw=.85,ls=":")
            ax.spines[["top","right"]].set_visible(False)
        osc.tick_params(bottom=False,labelbottom=False)
        decoded_ax.tick_params(axis="y",length=0)
        for label,col in zip(decoded_ax.get_yticklabels(),["#343738",COLORS["R"],COLORS["L"]]):
            label.set(color=col,weight="bold")
        decoded_ax.set_xlabel("Time from excerpt start (ms)")
        decoded_ax.set_xticks(np.arange(0,bounds[-1]+1,100))
    crop = "tight" if pdf is None else None
    fig.savefig(out,bbox_inches=crop,dpi=215)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("data","pdf","out"):
        p.add_argument(key,type=Path,nargs="?" if key == "pdf" else None)
    args=p.parse_args()
    with np.load(args.data) as data:
        draw(data,args.pdf,args.out)
