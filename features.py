#!/usr/bin/env -S uv run -q --script
# /// script
# dependencies = ["numpy"]
# ///
"""Log-mel features, the same as rustjay-audio's analysis core (`crates/rustjay-audio/src/analysis.rs`).

    features.py AUDIO OUT.npy          any file ffmpeg reads, at its own rate, channels averaged
    features.py --slakh DIR OUT_DIR    every <split>/<track>/mix.flac under DIR, to OUT_DIR/<split>/<track>.npy
    features.py --check LISTEN         parity with the engine: LISTEN is a release build of its
                                       `listen` example (`cargo build -p rustjay-audio --release --example listen`)

Frames are 1024 samples (Hann) every round(rate / 100) samples, the first one after the first hop
(the window before the input is zeros). Each is 80 bands of ln(1 + mel(|X|)), the mel bank built for
the file's rate. Saved as float16 (frames, 80); the model's positive frame-to-frame difference is
computed when training reads them.

The engine's frame is 1024 samples only at 44.1 and 48 kHz, which is all of this repo's audio
(Slakh, the renders). At other rates it scales to 21-32 ms (`window_len` in the engine's
analysis.rs), so features made here at those rates wouldn't match it.
"""
import math
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

WIN, BANDS, LO, HI, FPS = 1024, 80, 30.0, 17_000.0, 100
F32 = np.float32


def mel_bank(rate):
    """The engine's triangular mel filters as a (BANDS, WIN // 2 + 1) matrix, in its f32 arithmetic."""
    to_mel = lambda f: F32(2595.0) * np.log10(F32(1.0) + f / F32(700.0))
    to_hz = lambda m: F32(700.0) * (F32(10.0) ** (m / F32(2595.0)) - F32(1.0))
    lo, hi = to_mel(F32(LO)), to_mel(F32(min(HI, rate / 2.0)))
    edges = [to_hz(lo + (hi - lo) * F32(i) / F32(BANDS + 1)) for i in range(BANDS + 2)]
    bin_hz = F32(rate) / F32(WIN)
    bank = np.zeros((BANDS, WIN // 2 + 1), F32)
    for b in range(BANDS):
        l, c, r = edges[b], edges[b + 1], edges[b + 2]
        first, last = math.ceil(l / bin_hz), min(math.floor(r / bin_hz), WIN // 2)
        for k in range(first, last + 1):
            f = F32(k) * bin_hz
            bank[b, k] = max(F32(0.0), (f - l) / (c - l) if f <= c else (r - f) / (r - c))
        if not bank[b].any():  # narrower than a bin: its nearest bin
            bank[b, min(math.floor(c / bin_hz + F32(0.5)), WIN // 2)] = 1.0
    return bank


def log_mel(x, rate):
    """(frames, BANDS) float32 log-mel of mono float32 samples `x`."""
    hop = max(1, math.floor(F32(rate) / F32(FPS) + F32(0.5)))
    n = len(x) // hop
    padded = np.concatenate([np.zeros(WIN, F32), np.asarray(x, F32)])
    window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(WIN) / WIN)).astype(F32)
    bank = mel_bank(rate)
    out = np.empty((n, BANDS), F32)
    for a in range(0, n, 4096):  # ponytail: chunks bound memory to ~4096 frames at a time
        ends = np.arange(a + 1, min(n, a + 4096) + 1) * hop  # each frame's last sample + 1, in x
        frames = np.lib.stride_tricks.sliding_window_view(padded, WIN)[ends] * window
        out[a:a + len(ends)] = np.log1p(np.abs(np.fft.rfft(frames, axis=1)).astype(F32) @ bank.T)
    return out


def decode(path):
    """Samples (channels averaged, as the engine downmixes) and the file's own rate."""
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                            "stream=sample_rate,channels", "-of", "csv=p=0", str(path)],
                           capture_output=True, text=True, check=True).stdout.split(",")
    rate, channels = int(probe[0]), int(probe[1])
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, "<f4").reshape(-1, channels).mean(axis=1, dtype=F32), rate


def extract(path, out):
    x, rate = decode(path)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part.npy")
    np.save(tmp, log_mel(x, rate).astype(np.float16))
    os.replace(tmp, out)  # a cache entry is whole or missing


def slakh(root, out_dir):
    jobs = [(t / "mix.flac", Path(out_dir) / t.parent.name / f"{t.name}.npy")
            for split in ("train", "validation", "test") for t in sorted((Path(root) / split).iterdir())
            if (t / "mix.flac").exists()]
    todo = [j for j in jobs if not j[1].exists()]
    print(f"{len(jobs) - len(todo)} cached, {len(todo)} to do", flush=True)
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as ex:
        for i, _ in enumerate(ex.map(extract, *zip(*todo)) if todo else []):
            if i % 50 == 0:
                print(f"{i + 1}/{len(todo)}", flush=True)


def check(listen):
    """The engine's own log-mel (`listen --mel`) on a test signal, at two rates."""
    for rate in (44_100, 48_000):
        t = np.arange(int(rate * 12.5)) / rate
        rng = np.random.default_rng(1)
        x = 0.3 * np.sin(2 * np.pi * (40 + 400 * t) * t)  # a sweep through the low bands
        x += 0.05 * rng.standard_normal(len(t)) * (np.sin(2 * np.pi * 2 * t) > 0)  # gated noise
        for k in range(1, 25):  # clicks, and a near-silent stretch at the end
            i = int(k * 0.5 * rate)
            x[i:i + 64] += 0.8
        x[int(rate * 12):] *= 1e-4
        x = x.astype(F32)
        with tempfile.TemporaryDirectory() as d:
            x.tofile(f"{d}/in.f32")
            subprocess.run([listen, "--mel", f"{d}/in.f32", str(rate), f"{d}/out.f32"], check=True)
            want = np.fromfile(f"{d}/out.f32", "<f4").reshape(-1, BANDS)
        got = log_mel(x, rate)
        assert got.shape == want.shape, (rate, got.shape, want.shape)
        err = np.abs(got - want).max()
        assert err < 1e-3, f"{rate} Hz: max |python - rust| = {err} at {np.unravel_index(np.abs(got - want).argmax(), got.shape)}"
        print(f"{rate} Hz: {len(got)} frames, max |python - rust| {err:.1e}")
    print("ok")


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 2 and a[0] == "--check":
        check(a[1])
    elif len(a) == 3 and a[0] == "--slakh":
        slakh(a[1], a[2])
    elif len(a) == 2 and not a[0].startswith("--"):
        extract(a[0], a[1])
    else:
        sys.exit(__doc__)
