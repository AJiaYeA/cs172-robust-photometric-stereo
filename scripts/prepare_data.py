"""Fetch the original single-view DiLiGenT release or use a local copy."""

import argparse
import hashlib
from pathlib import Path
import shutil
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "tmp" / "stage2" / "DiLiGenT.zip"
URL = ("https://drive.usercontent.google.com/download?"
       "id=1EgC3x8daOWL4uQmc6c4nXVe4mdAMJVfg&export=download&confirm=t")
SHA256 = "d13f54e1bcd3da9cc19e2ececc5ad1a768784448a7fbb9d4428dc64f86c3e9f9"


def download():
    if CACHE.resolve() != CACHE:
        raise ValueError(f"Unexpected cache location: {CACHE}")
    if not CACHE.exists():
        print(f"Downloading DiLiGenT.zip (850 MiB) to {CACHE}", flush=True)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(URL, timeout=120) as response:
            if response.headers.get_filename() != CACHE.name:
                raise ValueError("Expected DiLiGenT.zip. Supply a local archive instead.")
            with CACHE.open("xb") as output:
                shutil.copyfileobj(response, output, length=1024 * 1024)
    return CACHE


def prepare(archive):
    with archive.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != SHA256:
            raise ValueError(f"Wrong release or incomplete download: {archive}")

    # Keep only the data and official LS maps. Do not extract executable samples.
    with ZipFile(archive) as package:
        members = [m for m in package.infolist() if not m.is_dir() and (
            m.filename.startswith("DiLiGenT/pmsData/") or
            m.filename.endswith("_Normal_l2.mat")
        )]
        print(f"Verified SHA-256. Checking {len(members)} files in data/", flush=True)
        for member in members:
            relative = Path(member.filename).relative_to("DiLiGenT")
            path = ROOT / "data" / relative
            if path.resolve() != path or not path.is_relative_to(ROOT / "data"):
                raise ValueError(f"Unexpected output location: {path}")
            content = package.read(member)
            if path.exists():
                if path.read_bytes() != content:
                    raise FileExistsError(f"Refusing to replace different data: {path}")
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as output:
                output.write(content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path, nargs="?", help="path to the original DiLiGenT.zip")
    args = parser.parse_args()
    prepare(args.zip or download())
