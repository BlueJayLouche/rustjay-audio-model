#!/usr/bin/env python3
"""Score the engine's beat tracker against a render's labels.

    score.py LABELS.json BEATS.csv     the CSV from rustjay-audio's `listen --file` example

Per section and overall: beat F-measure (a beat within 70 ms of a label), the error of the matched
beats (median, p95 and mean, which is the tracker's latency), tempo Acc1 (within 4 %) and Acc2
(also at x2, x1/2, x3, x1/3), downbeat F-measure, and the seconds until the grid holds (the first
beat from which 8 in a row are matched at the right tempo).
"""
import bisect
import csv
import json
import statistics
import sys

WINDOW = 0.07


def nearest(xs, t):
    i = bisect.bisect_left(xs, t)
    return min(xs[max(0, i - 1):i + 1], key=lambda x: abs(x - t))


def f_measure(found, truth):
    """F of `found` against `truth`, each truth matched at most once, and the matched errors."""
    used, errs = set(), []
    for t in found:
        if not truth:
            break
        b = nearest(truth, t)
        if abs(t - b) <= WINDOW and b not in used:
            used.add(b)
            errs.append(t - b)
    p, r = len(errs) / max(1, len(found)), len(errs) / max(1, len(truth))
    return (2 * p * r / (p + r) if p + r else 0.0), errs


def score(labels, rows, start=0.0, end=float("inf")):
    beats = [b for b in labels["beats"] if start <= b < end]
    downs = [b for b in labels["downbeats"] if start <= b < end]
    got = [r for r in rows if start <= r["t"] < end]
    f, errs = f_measure([r["t"] for r in got], beats)
    df, _ = f_measure([r["t"] for r in got if r["bar"] == 0], downs)
    ratio = [r["bpm"] / labels["bpm"] for r in got]
    acc1 = sum(abs(x - 1) <= 0.04 for x in ratio) / max(1, len(ratio))
    acc2 = sum(any(abs(x / k - 1) <= 0.04 for k in (1, 2, 0.5, 3, 1 / 3)) for x in ratio) / max(1, len(ratio))
    ms = sorted(abs(e) * 1000 for e in errs)
    return {"beats": len(beats), "found": len(got), "F": round(f, 3),
            "err_ms_median": round(statistics.median(ms), 1) if ms else None,
            "err_ms_p95": round(ms[int(0.95 * (len(ms) - 1))], 1) if ms else None,
            "latency_ms": round(statistics.mean(errs) * 1000, 1) if errs else None,
            "acc1": round(acc1, 3), "acc2": round(acc2, 3), "downbeat_F": round(df, 3)}


def held_from(labels, rows):
    ok = [abs(r["t"] - nearest(labels["beats"], r["t"])) <= WINDOW and abs(r["bpm"] / labels["bpm"] - 1) <= 0.04
          for r in rows]
    return next((rows[i]["t"] for i in range(len(rows) - 7) if all(ok[i:i + 8])), None)


def main(labels_path, csv_path):
    labels = json.load(open(labels_path))
    rows = [{"t": float(r["t"]), "bar": int(r["beat_in_bar"]), "bpm": float(r["bpm"])}
            for r in csv.DictReader(open(csv_path)) if r["kind"] == "beat"]
    secs = labels["sections"] + [{"name": "end", "time": labels["seconds"]}]
    for a, b in zip(secs, secs[1:]):
        print(f'{a["name"]:>10} {a["time"]:7.1f}s', score(labels, rows, a["time"], b["time"]))
    print(f'{"all":>10}', score(labels, rows), "held from", held_from(labels, rows), "s")


def check():
    labels = {"bpm": 120.0, "beats": [i * 0.5 for i in range(16)], "downbeats": [i * 2.0 for i in range(4)]}
    rows = [{"t": i * 0.5 + 0.015, "bar": i % 4, "bpm": 120.0} for i in range(16)]
    s = score(labels, rows)
    assert s["F"] == 1.0 and s["latency_ms"] == 15.0 and s["acc1"] == 1.0 and s["downbeat_F"] == 1.0, s
    off = [dict(r, t=r["t"] + 0.25, bpm=60.0, bar=(r["bar"] + 1) % 4) for r in rows]  # off the beat, half tempo
    s = score(labels, off)
    assert s["F"] == 0.0 and s["acc1"] == 0.0 and s["acc2"] == 1.0 and s["downbeat_F"] == 0.0, s
    assert held_from(labels, rows) == 0.015 and held_from(labels, off) is None
    print("ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        check()
    elif len(sys.argv) == 3:
        main(*sys.argv[1:])
    else:
        sys.exit(__doc__)
