#!/usr/bin/env -S uv run -q --script
# /// script
# dependencies = ["numpy", "torch"]
# ///
"""Train the beat and onset activation model (rustjay-engine AUDIO_ML.md, Model).

    train.py OUT_DIR [STEPS]   train on Slakh train + the train renders, validating on Slakh validation +
                               the dev renders; the best checkpoint is OUT_DIR/best.pt
    train.py --eval CKPT [DB]  per-head F on Slakh validation, Slakh test and the eval renders, the
                               input DB decibels louder (or quieter)
    train.py --check

Input: the engine's log-mel (features.py) and its positive frame-to-frame difference. Row k of a
feature file is the engine's frame k + 1, whose window ends at (k + 1) / 100 s. An event at t is
first in the frame ending at or after it, row r = ceil(100 t) - 1, in that window's last 10 ms where
the Hann window barely weighs it. Its target is 1 a row later, near the window's centre, and 0.5 either
side (OFFSETS): a target of 1 at r itself cost 0.14 validation F. Each training crop is played at a
random level in GAIN_DB, so the heads don't depend on the input level: without it snare F fell from
0.67 to 0.43 at -20 dB. Validation and the checkpoint use the EMA of the weights.

Model: 3 causal 3x3 conv blocks (16, 32, 32 channels; BatchNorm, ELU, max-pool over frequency) ->
GRU(96) -> one logit per head. Causal in time, so it runs frame by frame in the engine.
"""
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
from features import BANDS, FPS, extract  # noqa: E402

HEADS = ["beat", "downbeat", "kick", "snare", "hats", "bass"]
ROOT = Path("/Volumes/Vid_archive/ColdStore/rustjay-audio-model")
SLAKH = ROOT / "slakh"
CROP, BATCH, RENDER_SHARE = 800, 32, 0.25
OFFSETS = ((0, 0.5), (1, 1.0), (2, 0.5))  # (rows after the event's first frame, target)
GAIN_DB = (-24.0, 18.0)  # mastered music runs to ~-7 dBFS, 13 dB over Slakh's mixes
# Peak picking: the refractory per head, in frames.
GAP = {"beat": 25, "downbeat": 100, "kick": 5, "snare": 5, "hats": 3, "bass": 5}
DEV_RENDERS = ["bass-grooves-s1", "crawdady-s1", "dolla-inspired-s1", "knife-inspired-s1",
               "proggy-s1", "proggy-s2", "proggy-s3", "proggy-s4", "proggy-s5"]


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        chans = [2, 16, 32, 32]
        self.convs = nn.ModuleList(
            nn.Sequential(nn.Conv2d(a, b, 3, padding=(0, 1)), nn.BatchNorm2d(b), nn.ELU(), nn.MaxPool2d((1, 2)))
            for a, b in zip(chans, chans[1:]))
        self.gru = nn.GRU(32 * (BANDS // 8), 96, batch_first=True)
        self.head = nn.Linear(96, len(HEADS))

    def forward(self, x):
        """Logits (B, T, heads) from log-mel (B, T, BANDS) and its positive difference (B, T, BANDS)."""
        h = torch.stack(x, 1) if isinstance(x, tuple) else x
        for conv in self.convs:
            h = conv(nn.functional.pad(h, (0, 0, 2, 0)))  # two frames of the past: causal in time
        h, _ = self.gru(h.permute(0, 2, 1, 3).flatten(2))
        return self.head(h)


def with_diff(mel):
    """(2, T, BANDS): log-mel and its positive rise, the first frame against zeros (as the engine starts)."""
    mel = np.asarray(mel, np.float32)
    return np.stack([mel, np.maximum(np.diff(mel, axis=0, prepend=np.float32(0)), 0)])  # float32: MPS has no f64


def gain(mel, db):
    """The log-mel of the same audio `db` decibels louder: mel(|X|) scales with the samples."""
    mel = np.asarray(mel, np.float32)
    return mel if db == 0 else np.log1p(np.expm1(mel) * np.float32(10 ** (db / 20)))


def crop(mel, a, db=0.0):
    """(2, <=CROP, BANDS) features of rows a..a+CROP, the rise taken against row a-1 (a >= 1)."""
    return with_diff(gain(mel[a - 1:a + CROP], db))[:, 1:]


def targets(events, n):
    """(n, heads) targets from each head's event times; None for a head with no labels (masked)."""
    y = np.zeros((n, len(HEADS)), np.float32)
    mask = np.ones(len(HEADS), np.float32)
    for h, times in enumerate(events):
        if times is None:
            mask[h] = 0
            continue
        rows = np.ceil(np.asarray(times) * FPS).astype(int) - 1
        for off, v in OFFSETS:
            r = rows[(rows + off >= 0) & (rows + off < n)] + off
            y[r, h] = np.maximum(y[r, h], v)
    return y, mask


def render_events(lab):
    notes = lambda name: sorted({n[0] for n in lab.get("notes", {}).get(name, [])}) or None
    return [lab["beats"], lab["downbeats"], lab["onsets"]["Kick"], lab["onsets"]["Clap"],
            lab["onsets"]["Hats"], notes("Bass")]


def slakh_events(lab):
    o = lab["onsets"]
    return [lab["beats"], lab["downbeats"], o["Kick"], o["Clap"], o["Hats"], o["Bass"]]


def load(kind, names):
    """[(name, (T, BANDS) float16 log-mel, (T, heads) targets, mask)] for a Slakh split or a render set."""
    out = []
    for name in names:
        if kind in ("train", "validation", "test"):
            feat, lab = SLAKH / "features" / kind / f"{name}.npy", SLAKH / "labels" / kind / f"{name}.json"
            events = slakh_events(json.loads(lab.read_text()))
        else:
            d = ROOT / kind / name
            feat = ROOT / "features-renders" / kind / f"{name}.npy"
            if not feat.exists():
                extract(d / "mix.flac", feat)
            events = render_events(json.loads((d / "labels.json").read_text()))
        mel = np.load(feat)
        y, m = targets(events, len(mel))
        out.append((name, mel, y, m))
    return out


def slakh_names(split):
    return sorted(p.stem for p in (SLAKH / "features" / split).glob("*.npy"))


def batch(sets, rng):
    """A batch of random CROP-frame crops: RENDER_SHARE of them from the renders."""
    xs, ys, ms = [], [], []
    for i in range(BATCH):
        pool = sets[1] if i < BATCH * RENDER_SHARE else sets[0]
        _, mel, y, m = pool[rng.randrange(len(pool))]
        a = rng.randrange(1, max(2, len(mel) - CROP))
        x, y = crop(mel, a, rng.uniform(*GAIN_DB)), y[a:a + CROP]
        pad = CROP - x.shape[1]
        xs.append(np.pad(x, ((0, 0), (0, pad), (0, 0))))
        ys.append(np.pad(y, ((0, pad), (0, 0))))
        ms.append(np.broadcast_to(m, y.shape) * (np.arange(CROP) < CROP - pad)[:, None])
    t = lambda a: torch.from_numpy(np.stack(a).astype(np.float32))
    return t(xs), t(ys), t(ms)


def device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def loss_fn(logits, y, m):
    w = 1.0 + 4.0 * (y > 0)  # events are ~1-5 % of frames
    bce = nn.functional.binary_cross_entropy_with_logits(logits, y, weight=w, reduction="none")
    return (bce * m).sum() / m.sum().clamp(min=1)


def activations(net, items, dev, db=0.0):
    """Sigmoid activations (T, heads) per track, run over the whole track (causal: as streamed)."""
    net.eval()
    out = []
    with torch.no_grad():
        for _, mel, _, _ in items:
            x = torch.from_numpy(with_diff(gain(mel, db))[None]).to(dev)
            out.append(torch.sigmoid(net(x))[0].cpu().numpy())
    return out


def peaks(a, threshold, gap):
    """Rows of local maxima over `threshold`, at least `gap` rows apart (the first wins)."""
    cand = np.flatnonzero((a[1:-1] > threshold) & (a[1:-1] >= a[:-2]) & (a[1:-1] > a[2:])) + 1
    keep, last = [], -gap
    for r in cand:
        if r - last >= gap:
            keep.append(r)
            last = r
    return np.array(keep, int)


def f_measure(found, truth, lo=-0.03, hi=0.07):
    """Each found time matches the nearest unused truth within [truth + lo, truth + hi]."""
    truth = np.sort(np.asarray(truth))
    used, tp = set(), 0
    for t in found:
        i = np.searchsorted(truth, t - hi)
        while i < len(truth) and truth[i] <= t - lo:
            if i not in used:
                used.add(i)
                tp += 1
                break
            i += 1
    p, r = tp / max(1, len(found)), tp / max(1, len(truth))
    return 2 * p * r / (p + r) if p + r else 0.0


def scores(acts, items, events, thresholds):
    """Mean F per head over the tracks that have its labels. Found events are at their frame's time,
    (row + 1) / 100 s; beats within +-70 ms as score.py, onsets -30/+70 ms as the DSP baseline."""
    out = {}
    for h, name in enumerate(HEADS):
        fs = []
        for a, (_, _, _, m), ev in zip(acts, items, events):
            if m[h] and ev[h] is not None and len(ev[h]):
                found = (peaks(a[:, h], thresholds[h], GAP[name]) + 1) / FPS
                win = (-0.07, 0.07) if h < 2 else (-0.03, 0.07)
                fs.append(f_measure(found, ev[h], *win))
        out[name] = round(float(np.mean(fs)), 3) if fs else None
    return out


def events_of(kind, names):
    if kind in ("train", "validation", "test"):
        return [slakh_events(json.loads((SLAKH / "labels" / kind / f"{n}.json").read_text())) for n in names]
    return [render_events(json.loads((ROOT / kind / n / "labels.json").read_text())) for n in names]


def tune(acts, items, events):
    """Per head, the threshold with the best mean F."""
    best = []
    for h in range(len(HEADS)):
        grid = [(t, scores(acts, items, events, [t] * len(HEADS))[HEADS[h]] or 0.0) for t in np.arange(0.1, 0.95, 0.05)]
        best.append(float(max(grid, key=lambda g: g[1])[0]))
    return best


def train(out_dir, steps):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev, rng = device(), random.Random(1)
    torch.manual_seed(1)
    renders = sorted(p.name for p in (ROOT / "renders-train").iterdir() if (p / "labels.json").exists())
    print("loading", flush=True)
    sets = (load("train", slakh_names("train")), load("renders-train", renders))
    val_names = slakh_names("validation")
    val = load("validation", val_names) + load("renders", DEV_RENDERS)
    val_ev = events_of("validation", val_names) + events_of("renders", DEV_RENDERS)
    print(f"train: {len(sets[0])} Slakh + {len(sets[1])} renders; validation: {len(val)}", flush=True)
    net = Net().to(dev)
    ema = torch.optim.swa_utils.AveragedModel(
        net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999), use_buffers=True)
    print(f"{sum(p.numel() for p in net.parameters())} parameters on {dev}; targets {OFFSETS}, gain {GAIN_DB} dB",
          flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    best, run, t0 = -1.0, 0.0, time.time()
    for step in range(1, steps + 1):
        net.train()
        x, y, m = (t.to(dev) for t in batch(sets, rng))
        loss = loss_fn(net(x), y, m)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        ema.update_parameters(net)
        run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
        if step % 100 == 0:
            print(f"step {step} loss {run:.4f} {(time.time() - t0) / step:.2f} s/step", flush=True)
        if step % 1000 == 0 or step == steps:
            acts = activations(ema.module, val, dev)
            th = tune(acts, val, val_ev)
            s = scores(acts, val, val_ev, th)
            mean = float(np.mean([v for v in s.values() if v is not None]))
            print(f"step {step} loss {run:.4f} validation F {s} mean {mean:.3f}", flush=True)
            if mean > best:
                best = mean
                torch.save({"net": ema.module.state_dict(), "thresholds": th, "step": step, "validation": s,
                            "targets": OFFSETS, "gain_db": GAIN_DB}, out_dir / "best.pt")


def evaluate(ckpt, db=0.0):
    c = torch.load(ckpt, map_location="cpu")
    dev = device()
    net = Net().to(dev)
    net.load_state_dict(c["net"])
    print(f"step {c['step']}, thresholds {dict(zip(HEADS, c['thresholds']))}, input {db:+g} dB")
    for kind, names in (("validation", slakh_names("validation")), ("renders", DEV_RENDERS), ("test", slakh_names("test")),
                        ("renders-eval", sorted(p.name for p in (ROOT / "renders-eval").iterdir()))):
        items = load(kind, names)
        print(kind, len(items), scores(activations(net, items, dev, db), items, events_of(kind, names), c["thresholds"]),
              flush=True)


def check():
    net = Net().eval()
    x = torch.randn(1, 2, 300, BANDS)
    y = net(x)
    assert y.shape == (1, 300, len(HEADS)), y.shape
    # Causal: a change at frame 200 changes nothing before it.
    x2 = x.clone()
    x2[:, :, 200] += 5.0
    d = (net(x2) - y).abs().amax(-1)[0]
    assert d[:200].max() == 0 and d[200] > 0, (d[:200].max(), d[200])
    # Targets: an event at 0.123 s is first in the frame ending at 0.13 s, row 12.
    t, m = targets([[0.123], None, [], [], [], []], 20)
    want = dict((12 + off, v) for off, v in OFFSETS)
    assert all(t[r, 0] == want.get(r, 0) for r in range(20)) and m[1] == 0 and t[:, 2].sum() == 0, t[:, 0]
    # Gain is exact in the mel domain; a crop's first rise is against the row before it, not zeros.
    mel = np.log1p(np.random.default_rng(1).uniform(0, 50, (900, BANDS))).astype(np.float32)
    assert np.allclose(gain(mel, -20), np.log1p(np.expm1(mel) * 0.1), atol=1e-5)
    assert np.allclose(crop(mel, 37), with_diff(mel)[:, 37:37 + CROP]), "crop's rise"
    assert np.allclose(crop(mel, 37, 6.0), with_diff(gain(mel, 6.0))[:, 37:37 + CROP], atol=1e-5)
    # Validation's path, as trained and evaluated (a float64 input fails here as on MPS).
    a = activations(net, [("t", mel.astype(np.float16), None, None)], torch.device("cpu"), -20.0)[0]
    assert a.shape == (900, len(HEADS)) and 0 <= a.min() and a.max() <= 1, a.shape
    # The diff starts against zeros and only rises.
    d = with_diff(np.array([[1.0] * BANDS, [0.5] * BANDS, [2.0] * BANDS]))
    assert (d[1, :, 0] == [1.0, 0.0, 1.5]).all(), d[1, :, 0]
    # Peaks, refractory and the matching window.
    a = np.zeros(100)
    a[[10, 12, 50]] = [0.9, 0.8, 0.6]
    assert list(peaks(a, 0.5, 5)) == [10, 50]
    assert f_measure([1.02, 2.10], [1.0, 2.0]) == 0.5  # 2.10 is 100 ms late
    print("ok")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["--check"]:
        check()
    elif len(a) in (2, 3) and a[0] == "--eval":
        evaluate(a[1], float(a[2]) if len(a) == 3 else 0.0)
    elif len(a) in (1, 2) and not a[0].startswith("--"):
        train(a[0], int(a[1]) if len(a) == 2 else 20000)
    else:
        sys.exit(__doc__)
