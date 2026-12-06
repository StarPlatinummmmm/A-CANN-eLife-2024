"""Retrieve the publisher's plates and movies from the versioned PMC archive."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import shutil
from urllib.request import urlopen

BASE = "https://pmc-oa-opendata.s3.amazonaws.com/PMC11262797.1/elife-87055-"
FILES = ([f"fig{i}.jpg" for i in range(1, 7)]
         + [f"app1-fig{i}.jpg" for i in range(1, 11)]
         + [f"video{i}.mp4" for i in range(1, 5)])

def retrieve(out):
    out.mkdir(exist_ok=True, parents=True)
    expected = json.loads((Path(__file__).resolve().parents[1] / "reference/publication-sha256.json").read_text())
    manifest = {}
    for name in FILES:
        target = out / name
        with tempfile.NamedTemporaryFile(dir=out) as tmp:
            h = hashlib.sha256()
            with urlopen(BASE + name, timeout=90) as response:
                while chunk := response.read(1024 * 1024):
                    tmp.write(chunk)
                    h.update(chunk)
            tmp.flush()
            if h.hexdigest() != expected[name]:
                raise ValueError(f"Archive checksum mismatch: {name}")
            if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() != h.hexdigest():
                raise FileExistsError(target)
            if not target.exists():
                shutil.copyfile(tmp.name, target)
        manifest[name] = h.hexdigest()
    (out / "sha256.json").write_text(json.dumps(manifest, indent=2) + "\n")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    retrieve(p.parse_args().output)
