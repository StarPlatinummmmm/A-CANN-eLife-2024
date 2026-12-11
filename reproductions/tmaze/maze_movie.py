"""Capture real rate fields, render the T-maze movie and pair its readout with Kay Fig. 4A."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import find_peaks
from alternation import ACTIVITY_CORNER_COLS, INPUT_CORNER_COLS, maze_mask, simulate, summarize, N

BLUE, RED, GREEN = "#365a9a", "#bd4142", "#419653"
ARM_COLORS = {"L": BLUE, "R": RED}


def capture(out, backend="canns"):
    times, fields, adaptations = [], [], []
    mask = maze_mask(INPUT_CORNER_COLS, backend) & maze_mask(ACTIVITY_CORNER_COLS, backend)
    rows, cols = np.where(mask)
    roi = np.s_[rows.min():rows.max()+1, cols.min():cols.max()+1]
    # In screen coordinates the animal travels up the stem. Positive lateral is left.
    def oriented(grid):
        return grid[roi].T[::-1, ::-1]

    def observe(i, time, grid, v, row, col):
        if 1.25 < time < 1.85 and i % 10 == 0:
            adaptation = np.zeros_like(grid)
            adaptation[row, col] = v
            adaptations.append(oriented(adaptation).astype("float32"))
            times.append(time)
            fields.append(oriented(grid).astype("float32"))

    trace = simulate(87055, backend, observe_state=observe)
    report, events = summarize(trace)
    assert report["branch_sequence"] == "LR"*9
    picked = np.array(events[11:15])
    troughs = find_peaks(-(trace[:,2]-trace[:,1]), prominence=.15)[0]
    bounds = np.searchsorted(troughs, picked)
    assert np.all(np.diff(bounds)==1)
    ends = trace[troughs[bounds[0]-1:bounds[-1]+1],0]
    times = np.array(times)
    keep = (times >= ends[0]) & (times < ends[-1])
    assert times[0] < ends[0] < ends[-1] < times[-1]
    np.savez_compressed(out/"frames.npz",time=times[keep],fields=np.asarray(fields)[keep],
                        adaptation=np.asarray(adaptations)[keep],mask=oriented(mask),trace=trace,bounds=ends,peaks=trace[picked,0],
                        top_col=cols.max())
    print("Cycle bounds:",ends,"; excursions:",trace[picked,0],flush=True)


def movie(data, out, encoder, *, adaptation=False):
    fields, mask, times, bounds = (data[k] for k in ("fields","mask","time","bounds"))
    stem = "t-maze-sweeps"
    prefix = "maze-frames"
    if adaptation:
        fields = data["adaptation"]
        stem = "t-maze-sfa"
        prefix = "maze-sfa-frames"
    palette = matplotlib.colormaps["jet"]
    if adaptation:
        palette = LinearSegmentedColormap.from_list("sfa",["#302D47","#554964","#825F76",
                                                           "#AB7C83","#D4A18D","#F4D6AF"])
    lut=np.uint8(palette(np.arange(256)/255)[:,:3]*255)
    peak=fields.max()
    fontfile=font_manager.findfont("DejaVu Sans")
    font=lambda size: ImageFont.truetype(fontfile,size)
    title, label, small = font(45),font(34),font(30)
    w,h=864,730
    scale=3.25
    size=tuple(round(n*scale) for n in mask.shape[::-1])
    x0,y0=(w-size[0])//2,117
    opening=Image.fromarray(mask.astype("uint8")*255).resize(size,Image.Resampling.NEAREST)
    stream=subprocess.Popen([encoder,"-loglevel","error","-y","-f","rawvideo","-vcodec","rawvideo",
        "-pix_fmt","rgb24","-s",f"{w}x{h}","-r","30","-i","-","-an","-c:v","libx264",
        "-preset","fast","-crf","17","-pix_fmt","yuv420p","-movflags","+faststart",str(out/(stem+".mp4"))],
        stdin=subprocess.PIPE)
    columns, rows = 5, 4
    tile = (648, 548)
    per_sheet = columns * rows
    sheets = []
    seq="RLRL"
    poster=int(np.argmin(np.abs(times-data["peaks"][0])))
    try:
        for j,(t,field) in enumerate(zip(times,fields)):
            frame=Image.new("RGB",(w,h),"white")
            raster=Image.fromarray(lut[np.uint8(255*np.clip(field/peak,0,1))]).resize(size,Image.Resampling.BILINEAR)
            frame.paste(raster,(x0,y0),opening)
            d=ImageDraw.Draw(frame)
            cycle=np.searchsorted(bounds[1:],t,side="right")
            d.text((w/2,13),f"{round((t-bounds[0])*1000)} ms",font=title,fill="#182d30",anchor="mt")
            d.text((x0,78),"L",font=label,fill=BLUE,anchor="lt")
            d.text((x0+size[0],78),"R",font=label,fill=RED,anchor="rt")
            loc=np.interp(t,data["trace"][:,0],data["trace"][:,1])
            sy=y0+(data["top_col"]-(loc+np.pi)*N/(2*np.pi)+.5)*scale
            sx=w/2-67
            d.line([(sx-23,sy-11),(sx-23,sy+11),(sx,sy),(sx-23,sy-11)],fill="#bf4335",width=5)
            d.text((w/2,h-25),(f"Cycle {cycle+1}" if adaptation else f"Cycle {cycle+1}   ·   {seq[cycle]} arm"),font=small,
                   fill="#45374b" if adaptation else ARM_COLORS[seq[cycle]],anchor="ms")
            if j==poster:
                frame.save(out/(stem+"-poster.png"))
            slot = j % per_sheet
            if slot == 0:
                sheet = Image.new("RGB", (columns*tile[0], rows*tile[1]), "white")
            sheet.paste(frame.resize(tile, Image.Resampling.LANCZOS),
                        (slot % columns * tile[0], slot // columns * tile[1]))
            if slot == per_sheet-1 or j == len(times)-1:
                name = f"{prefix}-{len(sheets)}.png"
                sheet.save(out/name)
                sheets.append(name)
            stream.stdin.write(frame.tobytes())
    finally:
        stream.stdin.close()
        if stream.wait():
            raise RuntimeError("Video encoder failed")

    manifest = dict(columns=columns, rows=rows, sheets=sheets, fps=30, poster=poster,
                    ms=np.rint((times-bounds[0])*1000).astype(int).tolist())
    name = "mazeSfaFrames" if adaptation else "mazeFrames"
    (out/(prefix+".js")).write_text("window."+name+" = "+json.dumps(manifest)+";\n")


def field_atlas(data, out):
    """Record unannotated maps on the native grid for the synchronized web player."""
    rates, feedback = data["fields"], data["adaptation"]
    mask, time, bounds = data["mask"], data["time"], data["bounds"]
    height, width = mask.shape
    columns = 10
    rows = int(np.ceil(len(time)/columns))
    peaks = [int(np.argmin(abs(time-p))) for p in data["peaks"]]
    y, x = np.unravel_index(rates[peaks[0]].argmax(), mask.shape)
    probe = feedback[:,y,x]
    sfa = LinearSegmentedColormap.from_list("sfa", ["#302D47","#554964","#825F76","#AB7C83","#D4A18D","#F4D6AF"])
    for name, frames, palette in [("r", rates, matplotlib.colormaps["jet"]), ("v", feedback, sfa)]:
        lut = np.uint8(255*palette(np.linspace(0,1,256))[:,:3])
        atlas = Image.new("RGB",(width*columns,height*rows),"white")
        maximum = frames.max()
        for i, field in enumerate(frames):
            values = field/maximum
            rgb = lut[np.uint8(255*np.clip(values,0,1))]
            rgb[~mask] = 255
            atlas.paste(Image.fromarray(rgb), ((i%columns)*width,(i//columns)*height))
        atlas.save(out/("maze-pair-v-linear.png" if name=="v" else "maze-pair-r.png"))
    # The cropped crossbar is centred on paper row N//2-1 and reflected in x.
    top_row = N//2 - 1 + width//2
    y_probe = int(data["top_col"])-191
    t_ms = (time-bounds[0])*1000
    plt.rcParams.update({"font.size":14, "axes.linewidth":1.25})
    fig,ax=plt.subplots(figsize=(7.8,3.1),layout="constrained")
    for row,label,color in [(127,"Junction","#263a3a"),(177,"Left arm","#365a9a"),
                            (77,"Right arm","#bd4142")]:
        ax.plot(t_ms,feedback[:,y_probe,top_row-row],label=label,color=color,lw=2.8)
    ax.set(xlabel="Time (ms)",ylabel="Adaptation V (model units)",ylim=(0,feedback.max()))
    ax.legend(ncol=3,frameon=False,loc="upper right",fontsize=13)
    ax.spines[["right","top"]].set_visible(False)
    fig.savefig(out/"maze-v-traces.png",dpi=180)
    plt.close(fig)
    pos = np.interp(time,data["trace"][:,0],data["trace"][:,1])
    manifest = dict(ms=np.rint((time-bounds[0])*1000).astype(int).tolist(),columns=columns,
                    width=width,height=height,peaks=peaks,cycle=np.searchsorted(bounds[1:],time).tolist(),
                    inputY=(data["top_col"]-(pos+np.pi)*N/(2*np.pi)+.5).round(2).tolist(),
                    probe=[int(x),int(y)],probeV=probe.round(6).tolist(),fps=30)
    (out/"maze-pair.js").write_text("window.mazePair = "+json.dumps(manifest)+";\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("encoder")
    parser.add_argument("--backend", choices=("canns", "numpy"), default="canns")
    args=parser.parse_args()
    capture(args.out, args.backend)
    with np.load(args.out/"frames.npz") as data:
        movie(data,args.out,args.encoder)
        movie(data,args.out,args.encoder,adaptation=True)
        field_atlas(data,args.out)
