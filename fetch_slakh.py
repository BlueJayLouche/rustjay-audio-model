#!/usr/bin/env python3
"""Download Slakh2100 (CC BY 4.0, 104 GB) from Zenodo in parallel byte ranges, then check and unpack it.

    fetch_slakh.py DIR          rerun to resume; DIR ends up holding slakh2100_flac_redux/

Zenodo serves about 150-250 kB/s a connection, so one stream takes days; 8 ranges in parallel.
"""
import hashlib, json, subprocess, sys, threading, time, urllib.request
from pathlib import Path

RECORD = "https://zenodo.org/api/records/4599666"
PARTS = 8
UA = {"User-Agent": "rustjay-audio-model"}


def fetch(url, part, start, end):
    """Append bytes start..end (inclusive) to `part`, resuming from its size, retrying on any error."""
    while (have := part.stat().st_size if part.exists() else 0) < end - start + 1:
        req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={start + have}-{end}"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r, part.open("ab") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
        except Exception as e:  # a dropped connection resumes where it stopped
            print(f"{part.name}: {e}; retrying", flush=True)
            time.sleep(15)


def main(out):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(urllib.request.Request(RECORD, headers=UA), timeout=60) as r:
        meta = json.load(r)["files"][0]
    size, md5, url = meta["size"], meta["checksum"].removeprefix("md5:"), meta["links"]["self"]
    step = -(-size // PARTS)
    parts = [out / f"part.{i}" for i in range(PARTS)]
    jobs = [threading.Thread(target=fetch, args=(url, p, i * step, min(size, (i + 1) * step) - 1)) for i, p in enumerate(parts)]
    for j in jobs:
        j.start()
    while any(j.is_alive() for j in jobs):
        done = sum(p.stat().st_size for p in parts if p.exists())
        print(f"{done / 1e9:.1f} of {size / 1e9:.1f} GB", flush=True)
        time.sleep(600)
    h = hashlib.md5()
    for p in parts:
        with p.open("rb") as f:
            while chunk := f.read(1 << 24):
                h.update(chunk)
    if h.hexdigest() != md5:
        sys.exit(f"md5 {h.hexdigest()}, Zenodo says {md5}: delete the parts and run again")
    cat = subprocess.Popen(["cat", *map(str, parts)], stdout=subprocess.PIPE)
    subprocess.run(["tar", "-xzf", "-", "-C", str(out)], stdin=cat.stdout, check=True)
    for p in parts:
        p.unlink()
    print("unpacked into", out)


if __name__ == "__main__":
    main(sys.argv[1]) if len(sys.argv) == 2 else sys.exit(__doc__)
