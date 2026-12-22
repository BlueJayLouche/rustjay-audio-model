#!/usr/bin/env python3
"""Slakh2100 labels in render.py's `labels.json` form, so score.py and the trainer read both.

    slakh_labels.py DIR OUT_DIR    every <split>/<track> under DIR to OUT_DIR/<split>/<track>.json
    slakh_labels.py --check

Beats and downbeats come from the stem MIDIs' tempo map and time signatures (every track's stems
share one): a beat on every 1/denominator note, a downbeat on every bar. Not `all_src.mid`'s: on 874
of the 1710 tracks it differs from the stems', the mix is rendered from the stems, and its first
tempo at tick 15232 (or a multiple) put labels seconds off the audio. Onsets are note-ons in the stems the mix renders
(`audio_rendered` in metadata.yaml):

- Kick: drum notes 35-36.
- Clap (snare and clap): 37-40.
- Hats: 42, 44, 46. (43 and 45 are toms.)
- Bass: every note of an `inst_class: Bass` stem.

Times are MIDI times; Slakh renders the mix from the stem MIDIs from time 0.
"""
import bisect
import json
import os
import statistics
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

CLASSES = {"Kick": {35, 36}, "Clap": {37, 38, 39, 40}, "Hats": {42, 44, 46}}


def midi(path):
    """(ticks per quarter, note-ons [(tick, note)], tempos [(tick, us per quarter)], meters [(tick, num, den)])."""
    data = Path(path).read_bytes()
    _, ntracks, division = struct.unpack(">HHH", data[8:14])
    if division & 0x8000:
        raise ValueError(f"{path}: SMPTE time division")
    notes, tempos, meters, pos = [], [], [], 14
    for _ in range(ntracks):
        assert data[pos:pos + 4] == b"MTrk", path
        end = pos + 8 + struct.unpack(">I", data[pos + 4:pos + 8])[0]
        pos, tick, status = pos + 8, 0, 0

        def vlq():
            nonlocal pos
            v = 0
            while True:
                b = data[pos]
                pos += 1
                v = v << 7 | b & 0x7F
                if not b & 0x80:
                    return v

        while pos < end:
            tick += vlq()
            if data[pos] & 0x80:
                status = data[pos]
                pos += 1
            if status == 0xFF:
                kind = data[pos]
                pos += 1
                n = vlq()
                body = data[pos:pos + n]
                pos += n
                # Only well-formed ones: Track00444 has a tempo event hundreds of bytes long.
                if kind == 0x51 and n == 3:
                    tempos.append((tick, int.from_bytes(body, "big")))
                elif kind == 0x58 and n == 4:
                    meters.append((tick, body[0], 2 ** body[1]))
            elif status in (0xF0, 0xF7):
                pos += vlq()
            else:
                n = 1 if status & 0xF0 in (0xC0, 0xD0) else 2
                if status & 0xF0 == 0x90 and data[pos + 1] > 0:
                    notes.append((tick, data[pos]))
                pos += n
        pos = end
    return division, sorted(notes), sorted(tempos) or [(0, 500_000)], sorted(meters) or [(0, 4, 4)]


def clock(division, tempos):
    """Ticks to seconds through the tempo map."""
    starts, secs, t = [], [], 0.0
    for i, (tick, us) in enumerate(tempos):
        if i:
            t += (tick - tempos[i - 1][0]) * tempos[i - 1][1] / 1e6 / division
        starts.append(tick)
        secs.append(t)
    return lambda tick: (lambda i: secs[i] + (tick - starts[i]) * tempos[i][1] / 1e6 / division)(
        max(0, bisect.bisect_right(starts, tick) - 1))


def stems(meta):
    """{stem: {key: value}} from metadata.yaml's `stems:` block (stdlib: no yaml)."""
    out, cur = {}, None
    for line in Path(meta).read_text().splitlines():
        if line.startswith("  ") and not line.startswith("    ") and line.strip().endswith(":"):
            cur = out.setdefault(line.strip()[:-1], {})
        elif line.startswith("    ") and cur is not None and ":" in line:
            k, v = line.strip().split(":", 1)
            cur[k] = v.strip()
    return out


def labels(track, seconds):
    division, _, tempos, meters = midi(sorted((track / "MIDI").glob("*.mid"))[0])
    sec = clock(division, tempos)
    beats, downbeats, onsets = [], [], {k: [] for k in [*CLASSES, "Bass"]}
    # Beats: walk the bars meter by meter, each beat one 1/den note.
    for i, (tick, num, den) in enumerate(meters):
        step = division * 4 // den
        stop = meters[i + 1][0] if i + 1 < len(meters) else None
        k = 0
        while True:
            t = tick + k * step
            if (stop is not None and t >= stop) or sec(t) > seconds:
                break
            (downbeats if k % num == 0 else []).append(round(sec(t), 6))
            beats.append(round(sec(t), 6))
            k += 1
    for stem, m in stems(track / "metadata.yaml").items():
        mid = track / "MIDI" / f"{stem}.mid"
        if m.get("audio_rendered") != "true" or not mid.exists():
            continue
        d, notes, _, _ = midi(mid)
        assert d == division, f"{mid}: {d} ticks a quarter, the first stem {division}"
        for tick, note in notes:
            t = round(sec(tick), 6)
            if t > seconds:
                continue
            if m.get("is_drum") == "true":
                for name, keys in CLASSES.items():
                    if note in keys:
                        onsets[name].append(t)
            elif m.get("inst_class") == "Bass":
                onsets["Bass"].append(t)
    durations = [(nxt[0] if j + 1 < len(tempos) else None, us) for j, (nxt, (_, us)) in
                 enumerate(zip(tempos[1:] + [tempos[-1]], tempos))]
    weights = [(sec(e) if e is not None else seconds) - sec(t) for (t, _), (e, _) in zip(tempos, durations)]
    bpm = 60e6 / tempos[max(range(len(tempos)), key=lambda i: weights[i])][1]  # the longest-held tempo
    return {"bpm": round(bpm, 3), "seconds": seconds, "beats": beats, "downbeats": downbeats,
            "sections": [{"name": "song", "time": 0.0}],
            "onsets": {k: sorted(set(v)) for k, v in onsets.items()},
            "slakh": {"tempos": len(tempos), "meters": [[round(sec(t), 3), n, d] for t, n, d in meters]}}


def one(track, out):
    seconds = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                                    "csv=p=0", str(track / "mix.flac")], capture_output=True, text=True,
                                   check=True).stdout)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    tmp.write_text(json.dumps(labels(track, seconds)))
    os.replace(tmp, out)


def main(root, out_dir):
    jobs = [(t, Path(out_dir) / t.parent.name / f"{t.name}.json")
            for split in ("train", "validation", "test") for t in sorted((Path(root) / split).iterdir())
            if (t / "MIDI").is_dir()]
    todo = [j for j in jobs if not j[1].exists()]
    with ProcessPoolExecutor() as ex:
        list(ex.map(one, *zip(*todo))) if todo else None
    print(f"{len(jobs)} tracks labelled under {out_dir}")


def check():
    """A two-track MIDI: 120 then 60 BPM, 3/4 then 4/4, running status, a tom that isn't a hat."""
    vlq = lambda v: bytes(([0x80 | (v >> s) & 0x7F for s in (21, 14, 7) if v >> s] + [v & 0x7F]))
    def track(events):  # [(delta, bytes)]
        body = b"".join(vlq(d) + e for d, e in events) + b"\x00\xff\x2f\x00"
        return b"MTrk" + struct.pack(">I", len(body)) + body
    def song(*tracks):
        return b"MThd" + struct.pack(">IHHH", 6, 1, len(tracks), 96) + b"".join(tracks)
    tempo = lambda us: b"\xff\x51\x03" + us.to_bytes(3, "big")
    # all_src.mid as Slakh's often is: its first tempo at tick 15232, so it must not be the clock.
    decoy = track([(15232, tempo(500_000))])
    # Tempo track: 120 BPM, 3/4; after one bar (288 ticks) 60 BPM and 4/4.
    conductor = track([(0, tempo(500_000)), (0, b"\xff\x58\x04\x03\x02\x18\x08"),
                       (0, b"\xff\x51\x05\x7f\xff\xff\xff\xff"),  # malformed: ignored
                       (288, tempo(1_000_000)), (0, b"\xff\x58\x04\x04\x02\x18\x08")])
    # Drums: kick at 0, then (running status) a tom 45, a hat 42 and a snare 38, a quarter apart,
    # and a note-on with velocity 0 (a note-off) that isn't an onset.
    drums = track([(0, b"\x99\x24\x64"), (96, b"\x2d\x64"), (96, b"\x2a\x64"), (96, b"\x26\x64"),
                   (0, b"\x26\x00")])
    bass = track([(48, b"\x90\x28\x64"), (480, b"\x28\x64")])
    unheard = track([(96, b"\x90\x2a\x64")])
    with tempfile.TemporaryDirectory() as d:
        t = Path(d)
        (t / "MIDI").mkdir()
        (t / "all_src.mid").write_bytes(song(decoy, drums, bass))
        (t / "MIDI" / "S00.mid").write_bytes(song(conductor, drums))
        (t / "MIDI" / "S01.mid").write_bytes(song(conductor, bass))
        (t / "MIDI" / "S02.mid").write_bytes(song(conductor, unheard))
        (t / "metadata.yaml").write_text(
            "stems:\n  S00:\n    audio_rendered: true\n    inst_class: Drums\n    is_drum: true\n"
            "  S01:\n    audio_rendered: true\n    inst_class: Bass\n    is_drum: false\n"
            "  S02:\n    audio_rendered: false\n    inst_class: Bass\n    is_drum: false\n")
        lab = labels(t, 6.0)
    # Bar 1 (3/4 at 120): beats at 0, 0.5, 1.0. Then 4/4 at 60 from 1.5 s: a beat a second.
    assert lab["beats"] == [0.0, 0.5, 1.0, 1.5, 2.5, 3.5, 4.5, 5.5], lab["beats"]
    assert lab["downbeats"] == [0.0, 1.5, 5.5], lab["downbeats"]
    on = lab["onsets"]
    assert on["Kick"] == [0.0] and on["Hats"] == [1.0] and on["Clap"] == [1.5], on
    # Bass at tick 48 (0.25 s) and 528 (1.5 s + 240 ticks at 60 BPM = 4.0 s); S02 isn't rendered.
    assert on["Bass"] == [0.25, 4.0], on["Bass"]
    assert lab["bpm"] == 60.0, lab["bpm"]  # held 4.5 s of the 6
    print("ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        check()
    elif len(sys.argv) == 3:
        main(Path(sys.argv[1]), Path(sys.argv[2]))
    else:
        sys.exit(__doc__)
