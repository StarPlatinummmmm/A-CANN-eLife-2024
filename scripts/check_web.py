"""Check all model-generated assets which match the reviewed website exactly."""
import argparse
import hashlib
import json
from pathlib import Path

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("site", type=Path)
    root = p.parse_args().site
    expected = json.loads((Path(__file__).resolve().parents[1] / "reference/web-sha256.json").read_text())
    for name, digest in expected.items():
        f = root / name
        if hashlib.sha256(f.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {name}")
    print(f"{len(expected)} exact matches to the reviewed page.")
