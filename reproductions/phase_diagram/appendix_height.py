"""Appendix Fig. 3 adaptation scan with both historical speed conventions."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def prepare(root):
    folder=root/"height"
    folder.mkdir(exist_ok=True)
    for label,speed in (("script",.4/144*.55),("caption",.00051)):
        for k,ms in enumerate(np.array_split(np.linspace(3.12,3.2,100),8)):
            lines=[f"height/{label}-{m:.8f}.bin .19 {m:.16g} {speed:.16g} .4 {8*np.pi/speed:.16g} 1\n"
                   for m in ms]
            (folder/f"{label}-{k}.txt").write_text("".join(lines))


def summarize(root):
    rows=[]
    for job in sorted((root/"height").glob("*.txt")):
        for line in job.read_text().splitlines():
            path,alpha,m,v,width,duration,seq=line.split()
            duration=float(duration)
            data=np.fromfile(root/path,"<f8").reshape(-1,3)
            assert len(data)==round(duration/.3)
            keep=(np.arange(len(data))*.3)>.75*duration
            off,peak,_=data[keep].T
            forward=np.diff(np.unwrap(off))>=0
            # Simulator gain 5 vs historical gain 1 at identical recurrent current.
            hz=peak*1000
            f=hz[:-1][forward]
            r=hz[:-1][~forward]
            fh=f.mean() if len(f) else np.nan
            rh=r.mean() if len(r) else np.nan
            rows.append(dict(protocol=job.stem.split("-")[0],speed=float(v),alpha=float(alpha),
                             m=float(m),mbar=float(m)*48,n_forward=len(f),n_reverse=len(r),
                             mean_hz=hz.mean(),forward_hz=fh,reverse_hz=rh,
                             reverse_over_forward=rh/fh))
    data=pd.DataFrame(rows).sort_values(["protocol","m"])
    data.to_csv(root/"measured/appendix-height.csv",index=False)


def draw(out):
    from figures import layout,save
    fig,axes=layout(1,2,78)
    d=pd.read_csv(out/"measured/appendix-height.csv")
    for ax,field,lab in zip(axes[0],("reverse_over_forward","mean_hz"),
                            ("Reverse / forward peak rate","Average peak rate (Hz)")):
        for key,col,title in (("script","#1d6284","Historical script"),("caption","#ac570e","Caption speed")):
            s=d[d.protocol==key]
            ax.plot(s.m,s[field],color=col,lw=1,label=title)
        ax.set(xlabel="Adaptation strength, m",ylabel=lab)
        ax.legend(frameon=False)
    save(fig,out/"appendix-3-height")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["prepare","summarize","draw"])
    p.add_argument("root",type=Path)
    a=p.parse_args()
    {"prepare":prepare,"summarize":summarize,"draw":draw}[a.action](a.root)
