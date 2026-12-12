"""Extend every measured state boundary to 27 s, preserving the primary 10 s labels."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from measure_grid import measure, read_job


def run(root,prepare):
    measured=root/"measured"
    table=pd.read_csv(measured/"grid.csv.gz")
    table=table[table.boundary]
    folder=root/"long"
    folder.mkdir(exist_ok=True)
    if prepare:
        for j,part in enumerate(np.array_split(table.index,16)):
            rows=table.loc[part].itertuples()
            (folder/f"block-{j}.txt").write_text("".join(
                f"long/{r.name}.bin {r.alpha} {r.m} {r.speed} .4 27000 0\n" for r in rows))
        return
    records=[]
    for block in sorted(folder.glob("block-*.txt")):
        for path,cfg in read_job(block):
            series=np.fromfile(root/path,"<f8").reshape(9000,3)
            # Analyze the final 5.5 s at the same frequency resolution as the primary run.
            tail=series[-3333:]
            record=measure(tail,cfg | {"start_ms": 27000-len(tail)*3})
            records.append(dict(name=path.stem,**record))
    out=pd.DataFrame(records).merge(table[["name","state","frequency_hz"]],on="name",
                                    suffixes=("_27s","_10s"),validate="one_to_one")
    if len(out)!=len(table):
        raise ValueError("Incomplete extended grid")
    out.to_csv(measured/"boundary-27s.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--prepare",action="store_true")
    a=p.parse_args()
    run(a.root,a.prepare)
