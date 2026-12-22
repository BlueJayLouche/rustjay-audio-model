#!/usr/bin/env python3
"""Render an outline song to a mix, stems and exact labels with transit-cli.

    render.py SONG.toml OUT_DIR [--seed N] [--bpm X]   one render (OUT_DIR must not exist)
    render.py --train OUT FIRST COUNT                  COUNT outline --random songs from seed FIRST, at 110-175 BPM
    render.py --check                                  renders 4 bars and checks the labels against the audio

transit's .dawproject import brings in notes, tempo and markers but no devices (transit K117), so
every track arrives on the default instrument. This puts a sampler with one drum sample on each drum
track, a random macro oscillator patch on the rest, random track volumes and a random master
compressor, then bounces the mix and the stems (stems with the master compressor bypassed: a
compressor run on each stem alone is not that stem's part of the mix).

Labels are the notes: an onset is the note's time plus its sample's attack (the first sample at a
tenth of its peak), measured on the sample file. Beats and downbeats come from the tempo, 4/4.

Env: TRANSIT_CLI, OUTLINE (outline.py), KITS (a folder holding Kicks/, Claps/ and Hi Hats/).
"""
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import wave
import zipfile
import xml.etree.ElementTree as ET
from array import array
from pathlib import Path

HOME = Path.home()
TRANSIT = os.environ.get("TRANSIT_CLI", str(HOME / "developer/rust/transit/target/release/transit-cli"))
OUTLINE = os.environ.get("OUTLINE", str(HOME / "Documents/Bitwig Studio/outline/outline.py"))
KITS = Path(os.environ.get("KITS", HOME / "Library/Application Support/Bitwig/Bitwig Studio/installed-packages/5.0"
                                         "/Bitwig/Bitwig Drum Machines"))
RATE = 48000
DRUMS = {"Kick": "Kicks", "Clap": "Claps", "Hats": "Hi Hats"}  # outline's drum tracks, all on note 36
SAMPLES = (".wav", ".aif", ".aiff", ".flac")
# macro_oscillator models that play a pitch: 0-14, inharmonic string, modal (not speech, noise or drums)
PITCHED = list(range(15)) + [19, 20]


def transit(*args):
    """Run transit-cli; its replies as [(command, reply)]. Exits on a failed command."""
    r = subprocess.run([TRANSIT, *args], capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"transit-cli {args[0]}: {r.stderr.strip()}")
    return r.stdout


def decode(path, rate=RATE):
    """A file as mono float32 at `rate`."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return array("f", raw)


def attack(path):
    """Seconds from a sample's start to its first sample at a tenth of its peak, at the file's own rate
    (a resampler's filter moves the crossing: ffmpeg's to 48 kHz put a hat's 0.4 ms off transit's)."""
    rate = int(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=sample_rate", "-of", "csv=p=0", str(path)],
                              capture_output=True, text=True, check=True).stdout.split()[0])
    x = decode(path, rate)
    peak = max(map(abs, x))
    return next(i for i, v in enumerate(x) if abs(v) >= 0.1 * peak) / rate


def song(dawproject):
    """bpm, length in beats, sections [(name, beat)] and tracks {name: [(beat, beats, key, vel)]}."""
    with zipfile.ZipFile(dawproject) as z:
        root = ET.fromstring(z.read("project.xml"))
    bpm = float(root.find("Transport/Tempo").get("value"))
    names = {t.get("id"): t.get("name") for t in root.iter("Track")}
    tracks, end = {}, 0.0
    for lane in root.iter("Lanes"):
        if lane.get("track") not in names:
            continue
        notes = tracks.setdefault(names[lane.get("track")], [])
        for clip in lane.iter("Clip"):
            at = float(clip.get("time"))
            end = max(end, at + float(clip.get("duration")))
            notes += [(at + float(n.get("time")), float(n.get("duration")), int(n.get("key")), float(n.get("vel")))
                      for n in clip.iter("Note")]
    sections = [(m.get("name"), float(m.get("time"))) for m in root.iter("Marker")]
    return bpm, end, sections, tracks


def render(toml, out, seed=0, bpm=None):
    out = Path(out).resolve()
    out.mkdir(parents=True)
    text = Path(toml).read_text()
    if bpm:
        text = re.sub(r"(?m)^bpm\s*=.*$", f"bpm = {bpm}", text)
    (out / "song.toml").write_text(text)
    subprocess.run([sys.executable, OUTLINE, str(out / "song.toml")], check=True, capture_output=True)
    project = out / "song.dawproject"
    bpm, end, sections, tracks = song(project)

    # First pass: open, add the master, save, and learn transit's track ids (they follow the import's).
    base = out / "base.transit"
    insp = transit("run", "--cmd", "session.open=" + json.dumps({"path": str(project)}),
                   "--cmd", 'track.new={"name":"Master","kind":"master","format":"stereo"}',
                   "--save", str(base), "--inspect")
    ids = {t["name"]: t["id"] for t in json.loads(insp[insp.rindex("\n{\n") + 1:])["tracks"]}
    master = ids.pop("Master 1")
    if sorted(ids) != sorted(tracks):
        sys.exit(f"transit's tracks {sorted(ids)} are not the song's {sorted(tracks)}")

    r = random.Random(seed)
    cmds, choices, attacks = [], {}, {}
    for name, tid in ids.items():
        if name in DRUMS:
            pool = sorted(p for p in (KITS / DRUMS[name]).iterdir()
                          if p.suffix.lower() in SAMPLES and not p.name.startswith("."))
            sample = r.choice(pool)
            kit = out / "kit" / name
            kit.mkdir(parents=True)
            shutil.copy(sample, kit)  # a copy: the kit loader skips symlinks
            attacks[name] = attack(sample)
            cmds += [("mix.instrument", {"track": tid, "plugin": "sampler"}),
                     ("mix.sampler_load_kit", {"track": tid, "folder": str(kit), "replace": True})]
            choices[name] = {"sample": str(sample.relative_to(KITS)), "attack": attacks[name]}
        else:
            patch = {"model": r.choice(PITCHED), **{k: round(r.uniform(0, 100), 1) for k in ("harmonics", "timbre", "morph")}}
            cmds.append(("mix.instrument", {"track": tid, "plugin": "macro_oscillator", "params": patch}))
            choices[name] = {"macro_oscillator": patch}
        db = round(r.uniform(-6, 0) if name == "Kick" else r.uniform(-14, -3), 1)
        cmds.append(("mix.volume", {"tracks": [tid], "db": db}))
        choices[name]["volume_db"] = db
    comp = {"threshold": round(r.uniform(-30, -6), 1), "ratio": round(r.uniform(1.5, 8), 2),
            "attack": round(r.uniform(1, 30), 1), "release": round(r.uniform(30, 300)), "makeup": round(r.uniform(0, 6), 1)}
    choices["Master"] = {"compressor": comp}
    flac = {"format": "flac", "bit_depth": "24"}
    cmds += [("mix.insert", {"track": master, "slot": 0, "plugin": "compressor", "params": comp}),
             ("mix.insert_bypass", {"track": master, "slot": 0, "value": True}),
             ("file.bounce_stems", {"dir": str(out / "stems"), **flac}),
             ("mix.insert_bypass", {"track": master, "slot": 0, "value": False}),
             ("file.bounce_mix", {"path": str(out / "mix.flac"), "dither": False, **flac})]
    script = out / "render.script"
    script.write_text("".join(f"{c} {json.dumps(p)}\n" for c, p in cmds))
    log = transit("script", str(script), "--in", str(base))
    (out / "render.log").write_text(log)
    loaded = [json.loads(line.split(": ", 1)[1])["loaded"] for line in log.splitlines()
              if line.startswith("mix.sampler_load_kit:")]
    if loaded != [1] * len(attacks):  # a failed kit load is a reply, not an error
        sys.exit(f"kit loads {loaded}, see {out / 'render.log'}")

    beat = 60 / bpm
    labels = {
        "bpm": bpm, "seconds": end * beat, "rate": RATE,
        "beats": [i * beat for i in range(int(end))],
        "downbeats": [i * beat for i in range(0, int(end), 4)],
        "sections": [{"name": n, "time": t * beat} for n, t in sections],
        "onsets": {n: [t * beat + attacks[n] for t, *_ in tracks[n]] for n in attacks},
        "notes": {n: [[t * beat, d * beat, k, v] for t, d, k, v in ns] for n, ns in tracks.items()},
        "render": {"seed": seed, "tracks": choices},
    }
    (out / "labels.json").write_text(json.dumps(labels))
    return labels


def train(out, first, count):
    """outline's random songs, one per seed, each at a random tempo; a rerun skips finished ones."""
    out = Path(out).resolve()
    for seed in range(first, first + count):
        dest = out / f"train-{seed:05d}"
        if (dest / "labels.json").exists():
            continue
        shutil.rmtree(dest, ignore_errors=True)  # a render cut off half-way starts over
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, OUTLINE, "--random", str(seed)], cwd=tmp, check=True, capture_output=True)
            render(Path(tmp) / f"random-{seed}.toml", dest, seed=seed, bpm=random.Random(seed).randint(110, 175))
        print(dest.name, flush=True)


def check():
    """Every drum hit in a stem is its sample, placed where its label says, within a millisecond."""
    section = 'bars = 2\nfill = false\nplay = ["kick", "clap", "hats", "bass"]\n'
    toml = 'title = "check"\nbpm = 128\nchords = ["Am", "F"]\n' + "".join(f'[[section]]\nname = "{n}"\n' + section for n in "AB")
    ms = RATE // 1000
    global KITS
    with tempfile.TemporaryDirectory() as tmp:
        # A kit of known attacks: 5 ms of silence, a full-scale click, then decaying noise (a sharp
        # cross-correlation peak, and a crossing a resampler can't move). Real hats hover around a
        # tenth of their peak for a millisecond, which moves the crossing by 0.4 ms between two decodes.
        KITS = Path(tmp) / "kits"
        for i, folder in enumerate(DRUMS.values()):
            (KITS / folder).mkdir(parents=True)
            r = random.Random(i)
            pcm = [0] * 220 + [32767] + [int(20000 * r.uniform(-1, 1) * 0.5 ** (j / (300 + 300 * i))) for j in range(8000)]
            with wave.open(str(KITS / folder / "test.wav"), "wb") as w:
                w.setnchannels(1), w.setsampwidth(2), w.setframerate(44100)
                w.writeframes(array("h", pcm).tobytes())
        (Path(tmp) / "c.toml").write_text(toml)
        out = Path(tmp) / "out"
        labels = render(Path(tmp) / "c.toml", out, seed=1)
        assert all(abs(t["attack"] - 220 / 44100) < 1e-9 for n, t in labels["render"]["tracks"].items() if n in DRUMS)
        assert labels["beats"][:2] == [0.0, 60 / 128] and len(labels["downbeats"]) == 4
        for name, times in labels["onsets"].items():
            assert times and times == sorted(set(times)) and times[-1] > labels["seconds"] / 2, name  # both sections' clips
            x = decode(next((out / "stems").glob(f"* - {name}.flac")))
            s = decode(next((out / "kit" / name).iterdir()))[:10 * ms]
            lead = labels["render"]["tracks"][name]["attack"]
            # The first hit has nothing ringing under it: its onset by threshold is its label.
            t = times[0]
            win = x[:int((t + 0.05) * RATE)]
            first = next(i for i, v in enumerate(win) if abs(v) >= 0.1 * max(map(abs, win)))
            assert abs(first / RATE - t) < 0.00025, (name, t, first / RATE)
            # Every hit: the sample lines up with the stem (a tail left ringing doesn't move the peak).
            for t in times:
                start = round((t - lead) * RATE)
                lag = max(range(-3 * ms, 3 * ms + 1), key=lambda g: sum(map(float.__mul__, s, x[start + g:start + g + len(s)]))
                          if start + g >= 0 else float("-inf"))
                assert abs(lag) <= ms, (name, t, lag / RATE)
            print(f"{name}: {len(times)} hits on their labels")
    print("ok")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["--check"]:
        check()
    elif a[:1] == ["--train"] and len(a) == 4:
        train(a[1], int(a[2]), int(a[3]))
    elif len(a) >= 2:
        opt = dict(zip(a[2::2], a[3::2]))
        render(a[0], a[1], seed=int(opt.get("--seed", 0)), bpm=opt.get("--bpm"))
    else:
        sys.exit(__doc__)
