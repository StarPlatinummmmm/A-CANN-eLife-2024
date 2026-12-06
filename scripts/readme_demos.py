"""Render the two README loops from the website build's actual rate fields.

Usage: python scripts/readme_demos.py build/elife/site/atlas/joint-study assets
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import find_peaks


WIDTH, HEIGHT = 720, 480
N_FRAMES, DURATION_MS = 62, 80
INK, BLUE, CUE, RULE = "#243947", "#2266cc", "#ad482b", "#c5d0d3"
# Each panel occupies about 100 mm of a 210 mm figure.
FONT = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), round(8 / 72 * WIDTH / (100 / 25.4)))


def read_export(path):
    return json.loads(path.read_text().split("=", 1)[1].strip().rstrip(";"))


def text(draw, xy, value, anchor="mm", fill=INK):
    draw.text(xy, value, anchor=anchor, fill=fill, font=FONT)


def linear_frames(atlas):
    series = read_export(atlas / "linear-trace-peak-times.js")
    positions = np.array(series["pos"])
    cue = np.array(series["input"])
    activity = np.array(series["activity"]) / 255
    offsets = np.array(series["center"]) - cue
    peaks = find_peaks(offsets, prominence=.1)[0]
    start, stop = peaks[len(peaks)//2:len(peaks)//2+3:2]
    # Follow the moving input so a two-cycle excerpt closes at the same phase.
    # Fixed track marks below drift by exactly one spacing over the excerpt.
    step = cue[stop] - cue[start]
    x = np.linspace(-1.5, 1.5, 589)
    px = np.arange(85, 674)
    base, amplitude = 320, 205
    for index in np.linspace(start, stop, N_FRAMES, endpoint=False):
        i = int(index)
        f = index - i
        loc = (1-f)*cue[i] + f*cue[i+1]
        r = (1-f)*activity[i] + f*activity[i+1]
        rates = np.interp(x + loc, positions, r, period=2*np.pi)
        points = list(zip(px.tolist(), (base - amplitude*rates).round().astype(int).tolist()))
        frame = Image.new("RGB", (WIDTH, HEIGHT), "white")
        d = ImageDraw.Draw(frame)
        text(d, (85, 38), "Population firing rate", "lm", BLUE)
        text(d, (673, 38), "Moving input  →", "rm", CUE)
        for value in (0, .5, 1):
            y = base-amplitude*value
            d.line((81,y,673,y), fill="#e2e8e9", width=1)
            text(d, (73,y), f"{value:g}", "rm")
        d.polygon([(85,base), *points, (673,base)], fill="#deebfc")
        d.line(points, fill=BLUE, width=5, joint="curve")
        center = int(px[len(px)//2])
        for y in range(80, base, 12):
            d.line((center,y,center,min(y+6,base)), fill=CUE, width=3)
        d.line((85,base,673,base), fill=INK, width=2)
        for value in (-1, 0, 1):
            xp = center+196*value
            d.line((xp,base,xp,base+5),fill=INK,width=2)
            text(d,(xp,base+21),str(value))
        text(d,(center,378),"Position relative to input (rad)")
        # A strip of physical track, translated by the simulated input position.
        d.line((85,428,673,428),fill=RULE,width=2)
        shift = (loc-cue[start])/step
        for tick in range(-8,9):
            xp = center + (tick-shift)*step*196
            if 85 <= xp <= 673:
                d.line((xp,428,xp,436),fill="#73878d",width=2)
        d.polygon([(center-6,415),(center+6,415),(center,425)],fill=CUE)
        text(d,(center,457),"Track in the moving frame")
        yield frame


def maze_frames(atlas):
    data = read_export(atlas / "maze-pair.js")
    # Peak-to-peak across two cycles, retaining both branches of the rate field.
    start, stop = data["peaks"][0], data["peaks"][2]
    w, h, columns = data["width"], data["height"], data["columns"]
    with Image.open(atlas / "maze-pair-r.png") as image:
        sheet = image.convert("RGB")
    scale = 2
    left, top = (WIDTH-scale*w)//2, 83
    ramp = (matplotlib.colormaps["jet"](np.linspace(0,1,77))[:,:3] * 255).astype("uint8")
    for index in np.linspace(start, stop, N_FRAMES, endpoint=False):
        i = round(index)
        x, y = i%columns*w, i//columns*h
        field = sheet.crop((x,y,x+w,y+h)).resize((scale*w,scale*h), Image.Resampling.BILINEAR)
        frame = Image.new("RGB", (WIDTH, HEIGHT), "white")
        frame.paste(field,(left,top))
        d = ImageDraw.Draw(frame)
        text(d,(left+8,48),"Left arm", "lm")
        text(d,(left+scale*w-8,48),"Right arm", "rm")
        # The source coordinates are already oriented for an animal facing up.
        sy = top + scale*data["inputY"][i]
        sx = WIDTH//2 - 22
        d.polygon([(sx-13,sy-6),(sx-13,sy+6),(sx,sy)], fill=CUE, outline="white", width=2)
        text(d,(WIDTH//2,454),"Firing rate", "rm")
        text(d,(WIDTH//2+10,454),"Low","lm")
        for k,color in enumerate(ramp):
            x0=WIDTH//2+57+k
            d.line((x0,450,x0,458),fill=tuple(color))
        text(d,(WIDTH//2+143,454),"High","lm")
        yield frame


def save_gif(frames, destination, provenance):
    frames = list(frames)
    samples = Image.new("RGB", (180*8,120*((len(frames)+7)//8)), "white")
    for i, frame in enumerate(frames):
        samples.paste(frame.resize((180,120)), (180*(i%8),120*(i//8)))
    palette = samples.quantize(colors=192)
    indexed = [f.quantize(palette=palette,dither=Image.Dither.NONE) for f in frames]
    indexed[0].save(destination,save_all=True,append_images=indexed[1:],loop=0,
                    duration=DURATION_MS,disposal=1,optimize=False,comment=provenance)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    provenance = (args.atlas / "simulation.json").read_bytes()
    save_gif(linear_frames(args.atlas),args.output/"demo-linear-sweeps.gif",provenance)
    save_gif(maze_frames(args.atlas),args.output/"demo-tmaze-sweeps.gif",provenance)
