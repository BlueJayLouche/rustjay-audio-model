#!/usr/bin/env -S uv run -q --script
# /// script
# dependencies = ["numpy", "torch"]
# ///
"""A checkpoint as the engine's `beat.bin`, and `golden.bin` for its parity test.

    export.py CKPT OUT_DIR [FEATURES.npy]

`beat.bin`, all little-endian:
    b"RJBM", u32 version (1)
    u32 bands, c1, c2, c3, hidden, heads
    f32 threshold[heads], u32 gap[heads]        peak picking, as validation tuned it
    per conv block: f32 w[c_out][c_in][3][3], b[c_out]   BatchNorm folded in
    GRU: f32 w_ih[3 hidden][c3 bands / 8], w_hh[3 hidden][hidden], b_ih[3 hidden], b_hh[3 hidden]
         (gates r, z, n, as PyTorch)
    head: f32 w[heads][hidden], b[heads]

`golden.bin`: u32 frames, bands, heads; f32 log-mel[frames][bands]; f32 sigmoid[frames][heads], from
the unfolded PyTorch model on rows 1000.. of FEATURES (default: a CC0 eval render), its state starting
from zeros as the engine's does.
"""
import struct
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from train import BANDS, GAP, HEADS, ROOT, Net, with_diff  # noqa: E402

GOLDEN_FROM, GOLDEN_FRAMES = 1000, 400


def folded(block):
    conv, bn = block[0], block[1]
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    return conv.weight * s[:, None, None, None], (conv.bias - bn.running_mean) * s + bn.bias


def export(ckpt, out_dir, features):
    c = torch.load(ckpt, map_location="cpu")
    net = Net()
    net.load_state_dict(c["net"])
    net.eval()
    chans = [b[0].out_channels for b in net.convs]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    f32 = lambda t: np.ascontiguousarray(t.detach().numpy(), "<f4").tobytes()
    blob = [b"RJBM", struct.pack("<7I", 1, BANDS, *chans, net.gru.hidden_size, len(HEADS)),
            np.asarray(c["thresholds"], "<f4").tobytes(), np.asarray([GAP[h] for h in HEADS], "<u4").tobytes()]
    for block in net.convs:
        blob += [f32(t) for t in folded(block)]
    g = net.gru
    blob += [f32(g.weight_ih_l0), f32(g.weight_hh_l0), f32(g.bias_ih_l0), f32(g.bias_hh_l0),
             f32(net.head.weight), f32(net.head.bias)]
    (out / "beat.bin").write_bytes(b"".join(blob))

    mel = np.load(features).astype(np.float32)[GOLDEN_FROM:GOLDEN_FROM + GOLDEN_FRAMES]
    with torch.no_grad():
        y = torch.sigmoid(net(torch.from_numpy(with_diff(mel)[None])))[0].numpy()
    (out / "golden.bin").write_bytes(struct.pack("<3I", len(mel), BANDS, len(HEADS))
                                     + mel.astype("<f4").tobytes() + y.astype("<f4").tobytes())
    print(f"{out / 'beat.bin'}: {(out / 'beat.bin').stat().st_size} bytes, "
          f"step {c['step']}; golden: {len(mel)} frames of {Path(features).name}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) not in (2, 3):
        sys.exit(__doc__)
    export(a[0], a[1], a[2] if len(a) == 3 else ROOT / "features-renders/renders-eval/proggy-basic01.npy")
