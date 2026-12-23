#!/usr/bin/env python3
"""The train renders' drum pool: Bitwig's factory one-shots, linked into Kicks/, Claps/ and Hi Hats/.

    kits.py OUT_DIR      then: KITS=OUT_DIR python3 render.py --train ...

`Bitwig Drum Machines` is already sorted into those folders. `Classic Drum Machines` (13 machines) is
sorted by each file's name: Kick..., Snare... or Clap... (the Clap track carries both, as the eval
kits' snares do), Hi-Hat.... Links are named "<source> - <file>"; labels.json records the path. Renders
1-60 used `Bitwig Drum Machines` alone, 61-180 this pool.
"""
import os
import sys
from pathlib import Path

BITWIG = Path.home() / "Library/Application Support/Bitwig/Bitwig Studio/installed-packages/5.0/Bitwig"
SAMPLES = (".wav", ".aif", ".aiff", ".flac")


def folder(name):
    n = name.lower()
    return "Kicks" if n.startswith("kick") else "Claps" if n.startswith(("snare", "clap")) else \
        "Hi Hats" if n.startswith("hi-hat") else None


def main(out):
    links = [(p, f, "BDM") for f in ("Kicks", "Claps", "Hi Hats") for p in (BITWIG / "Bitwig Drum Machines" / f).iterdir()]
    links += [(p, folder(p.name), "CDM " + p.parent.name) for p in (BITWIG / "Classic Drum Machines").rglob("*")]
    n = 0
    for src, f, source in sorted((l for l in links if l[1]), key=lambda l: str(l[0])):
        if src.suffix.lower() in SAMPLES and not src.name.startswith("."):
            dst = Path(out) / f / f"{source} - {src.name}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                os.symlink(src, dst)
            n += 1
    print(f"{n} samples under {out}")


if __name__ == "__main__":
    main(sys.argv[1]) if len(sys.argv) == 2 else sys.exit(__doc__)
