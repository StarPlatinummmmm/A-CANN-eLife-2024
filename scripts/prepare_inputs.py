"""Verify the supplied Kay PDF and fetch the other three reference files for the website."""
import argparse
import hashlib
from pathlib import Path
import os
import tempfile
from urllib.request import Request, urlopen

from build_web import INPUTS

URLS = {
    "elife-87055.pdf": "https://bushlab-ucl.github.io/assets/pdf/eLife2024.pdf",
    "wang-fig1.jpg": "https://pmc.ncbi.nlm.nih.gov/articles/instance/8594055/bin/nihms-1754646-f0001.jpg",
    "wang-fig3.jpg": "https://pmc.ncbi.nlm.nih.gov/articles/instance/8594055/bin/nihms-1754646-f0003.jpg",
}

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    folder = p.parse_args().inputs
    folder.mkdir(parents=True, exist_ok=True)
    kay = folder / "kay-cell.pdf"
    if not kay.is_file():
        p.error(f"Place the Kay et al. (Cell 2020) PDF at {kay}. See REPRODUCIBILITY.md.")
    if hashlib.sha256(kay.read_bytes()).hexdigest() != INPUTS[kay.name]:
        p.error(f"{kay} differs from the edition used for the published panel crops.")
    for name, url in URLS.items():
        target = folder / name
        if target.exists():
            if hashlib.sha256(target.read_bytes()).hexdigest() != INPUTS[name]:
                raise ValueError(f"Existing file differs from the cited edition: {target}")
            continue
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as f:
            tmp = Path(f.name)
            try:
                with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=90) as response:
                    while chunk := response.read(1024 * 1024):
                        f.write(chunk)
                f.flush()
                if hashlib.sha256(tmp.read_bytes()).hexdigest() != INPUTS[name]:
                    raise ValueError(f"Source returned different bytes for {name}. See REPRODUCIBILITY.md for offline input.")
                os.replace(tmp, target)
            finally:
                tmp.unlink(missing_ok=True)
