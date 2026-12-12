"""Verify study assets by format or by file digest."""
import argparse
import hashlib
import json
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

from PIL import Image


class LocalLinks(HTMLParser):
    def __init__(self, page):
        super().__init__()
        self.page = page

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key not in ("src", "href") or not value:
                continue
            url = urlsplit(value)
            if not url.scheme and not url.netloc and url.path:
                target = self.page.parent / unquote(url.path)
                if not target.is_file():
                    raise FileNotFoundError(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("site", type=Path)
    p.add_argument("--portable", action="store_true", help="Check generated assets across platforms")
    args = p.parse_args()
    root = args.site
    page = root / "studies/elife/index.html"
    LocalLinks(page).feed(page.read_text())
    expected = json.loads((Path(__file__).resolve().parents[1] / "reference/web-sha256.json").read_text())
    meta = json.loads((root / "atlas/joint-study/simulation.json").read_text())
    if not meta.get("experimental_panels", True):
        expected.pop("atlas/kay-cycling.png")
    for name, digest in expected.items():
        f = root / name
        if args.portable:
            if f.suffix == ".png":
                with Image.open(f) as image:
                    image.verify()
            elif not f.read_bytes().strip():
                raise ValueError(f"Empty asset: {name}")
        elif hashlib.sha256(f.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {name}")
    print(f"{len(expected)} assets verified.")
