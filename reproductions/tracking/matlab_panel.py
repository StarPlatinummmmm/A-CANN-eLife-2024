"""Run a released one-dimensional MATLAB panel in an isolated, headless Octave directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


def render_surfaces(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.io import loadmat

    data = loadmat(path, squeeze_me=True)
    fig = plt.figure(figsize=(8,6))
    ax = fig.add_subplot(projection="3d")
    for k in (1, 2):
        prefix = f"s{k}_"
        x, y, z, rgb = (data[prefix+p] for p in ("xdata","ydata","zdata","cdata"))
        assert x.shape == y.shape == z.shape == rgb.shape[:2]
        ax.plot_surface(x,y,z,facecolors=np.clip(rgb,0,1),shade=False,
                        linewidth=0,alpha=0.7,rstride=1,cstride=1)
    for k in range(1,5):
        prefix = f"l{k}_"
        x,y,z = (data[prefix+p] for p in ("xdata","ydata","zdata"))
        ax.plot(x,y,z,color=data[prefix+"color"],marker=data[prefix+"marker"],
                linestyle=data[prefix+"linestyle"],linewidth=data[prefix+"linewidth"],
                markersize=data[prefix+"markersize"])
    azimuth, elevation = data["view"]
    # Octave's azimuth zero looks down the negative y direction.
    ax.view_init(elev=elevation,azim=azimuth-90)
    for axis in "xyz":
        limits = data[axis+"lim"]
        ticks = np.atleast_1d(data[axis+"tick"])
        getattr(ax,"set_"+axis+"ticks")(ticks[(ticks>=limits[0]) & (ticks<=limits[1])])
        getattr(ax,"set_"+axis+"lim")(limits)
    ax.set(xlabel="Neural position x",ylabel="Time",zlabel="U(x,t)")
    ax.grid(False)
    fig.savefig(path.with_name(path.stem.replace("surface","figure")+".png"),dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--octave-prefix", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    text = source.read_text()
    # Real recurrent convolution is required before rectification. Octave's
    # complex max comparisons can otherwise turn tiny FFT residuals into an
    # order-one change in a neuron's update.
    text, count = re.subn(r"\bifft\s*\(", "real_ifft(", text)
    edits = {"real_ifft_calls": count}
    if source.name in {"fig_2D.m", "fig_2E.m", "fig_2F.m"}:
        # Only the final quarter is recorded. The loop's own counter determines
        # the exported length, including its floating-point stopping convention.
        storage = "ceil(T/dt/4)+2"
        for name in ("r_t", "U_t", "I_t"):
            text = text.replace(f"{name} = zeros(N,length(T/dt));",
                                f"{name} = zeros(N,{storage});")
        marker = text.index("t = t + dt;")
        stop = re.search(r"^end\s*$", text[marker:], re.M)
        assert stop is not None
        cut = marker + stop.end()
        text = text[:cut] + "\n" + "\n".join(
            f"{name} = {name}(:,1:j-1);" for name in ("r_t", "U_t", "I_t")) + "\n" + text[cut:]
        text = text.replace("alpha(.7);", "set(findobj(gca,'type','surface'),'facealpha',0.7);")
        edits.update(preallocate_output=True, surface_opacity=0.7)
        if source.name == "fig_2D.m":
            # The sole consumer is a commented-out plot. The raw lag L is retained.
            unused = "L_diff = L(time);\nL_diff = smoothdata(L_diff,'gaussian',20);"
            assert text.count(unused) == 1
            text = text.replace(unused, "% Unused smoothed diagnostic omitted in Octave.")
            edits["omitted_unused_diagnostic"] = "L_diff"
    if source.name == "fig5bcd.m":
        # Keep both electrode probes and all timesteps. Save one frame of the
        # illustrative animation. Neither plotting nor decoding drives the model.
        text = text.replace("ccc\n", "clear all; close all; clc;\n", 1)
        text = text.replace("center=expectation2(r);", "center=hub_expectation2(r);")
        text = text.replace("if i/5 == floor( i/5)", "if i == 6000")
        text = text.replace("ifft2(Jfft.*fft2(r))", "real(ifft2(Jfft.*fft2(r)))")
        start = text.index("    for x = 1: N")
        stop = text.index("    Iext(:,1:N/4)",start)
        text = text[:start] + (
            "    dis = min(abs(X-loc),2*pi-abs(X-loc));\n"
            "    dis_y = min(abs(Y-loc_y),2*pi-abs(Y-loc_y));\n"
            "    Iext = alpha/(2*pi*a^2)*(exp(-(dis.^2+dis_y.^2)/8/a^2)+randn(N,N).*a_noise);\n"
        ) + text[stop:]
        edits.update(input_grid="vectorized Gaussian; random draws in column-major order",
                     plot_frame=6000,readout="Hub population vector in place of missing expectation2")
    if re.search(r"^toc\b",text,re.M) and not re.search(r"^tic\b",text,re.M):
        text = re.sub(r"^clear all\s*$", "clear all\ntic;", text, count=1, flags=re.M)
        edits["start_missing_timer"] = True
    text = re.sub(r"\bsurf\(", "checked_surf(", text)
    runtime = out / source.name
    runtime.write_text(text)
    dep = source.with_name("Ar_ratio.m")
    if dep.is_file():
        (out / dep.name).write_bytes(dep.read_bytes())
    prefix = args.octave_prefix.resolve(strict=True)
    helpers = Path(__file__).resolve().with_name("octave")
    env = dict(os.environ, OCTAVE_HOME=str(prefix), OCTAVE_EXEC_HOME=str(prefix),
               PATH=str(prefix/"bin")+":"+os.environ["PATH"], OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", GNUTERM="pngcairo", ACANN_OCTAVE_HELPERS=str(helpers),
               ACANN_PANEL_SCRIPT=str(runtime), ACANN_PANEL_OUTPUT=str(out))
    if "surface_opacity" in edits:
        env["ACANN_EXPORT_SURFACES"] = "1"
        edits["surface_renderer"] = "Matplotlib from Octave RGB surfaces and overlaid curve handles"
    with (out/"run.log").open("w") as f:
        subprocess.run([str(prefix/"bin/octave-cli"),"-qf",str(helpers/"export_panels.m")],
                       cwd=out, env=env, stdout=f,stderr=subprocess.STDOUT,check=True)
    surfaces = sorted(out.glob("surface-*.mat"))
    for path in surfaces:
        render_surfaces(path)
    artifacts = [out/"panel-data.mat", *sorted(out.glob("figure-*.png")), *surfaces]
    if len(artifacts)<2 or any(p.stat().st_size==0 for p in artifacts):
        raise ValueError("Expected both numerical data and at least one figure")
    result = dict(source=source.name,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  runtime_sha256=hashlib.sha256(runtime.read_bytes()).hexdigest(),edits=edits,
                  artifacts={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in artifacts})
    (out/"complete.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    main()
