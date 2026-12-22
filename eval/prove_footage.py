"""Can the check without labels be trusted? Runs it where the truth is known and compares. See specs/footage.md.

First `prove_footage.py record <folder> <site>...` runs the system over the film (needs the models, as long as the film). Then
`prove_footage.py <folder> <site>...`: the truth says who each track is and answers the questions a human would get. The score
from 20 people is set beside the score from everybody. `--strict` counts fewer tracks as known.
Sites: wt1, wt2 (WILDTRACK clips, mapped), wt1u, wt2u (the same without the map), 6p, terrace1 (EPFL, eval/get_epfl.py).
"""
import json, math, re, sys, xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from guardrails import footage as F

DATA = Path("data")
EPFL = {"6p": ("calibration-6p.txt", "gt_lab_6p.txt", (0, 0), (358, 360)), "terrace1": (None, "gt_terrace1.txt", (-500, -1500), (7500, 11000))}


def tsai(file):
    """World millimetres -> pixels of the 360 x 288 film, for one EPFL camera. Lens bend is left out: under 2 pixels here."""
    r = ET.parse(file).getroot(); g, i, e = (r.find(n).attrib for n in ("Geometry", "Intrinsic", "Extrinsic"))
    a, b, c = (float(e[k]) for k in ("rx", "ry", "rz")); s, k = np.sin, np.cos
    R = np.array([[k(b) * k(c), k(c) * s(a) * s(b) - k(a) * s(c), s(a) * s(c) + k(a) * k(c) * s(b)],
                  [k(b) * s(c), s(a) * s(b) * s(c) + k(a) * k(c), k(a) * s(b) * s(c) - k(c) * s(a)], [-s(b), k(b) * s(a), k(a) * k(b)]])
    T, f = np.array([float(e[k_]) for k_ in ("tx", "ty", "tz")]), float(i["focal"])

    def to(x, y):
        X = R @ (x, y, 0) + T
        if X[2] <= 0:
            return None
        return (f * X[0] / X[2] / float(g["dpx"]) + float(i["cx"])) / 2, (f * X[1] / X[2] / float(g["dpy"]) + float(i["cy"])) / 2
    return to


def flat(H):
    """Ground plan -> pixels, from the published camera view -> ground plan."""
    back = np.linalg.inv(H)

    def to(x, y):
        q, p = back @ (x, y, 1.0), None
        if abs(q[2]) > 1e-12:
            p = q[0] / q[2], q[1] / q[2]
            if (H @ (*p, 1.0))[2] * (H @ (180, 287, 1.0))[2] <= 0:       # beyond the horizon
                p = None
        return p
    return to


def who_is_where(site, films):
    """[(t, {camera: {person: foot pixel}})] for an EPFL site."""
    cal, gt, origin, dims = EPFL[site]
    if cal:
        rows = [[float(v) for v in x.split()] for x in (films / cal).read_text().splitlines() if x.strip() and not x.startswith("#")]
        blocks = (films / cal).read_text().split("# Ground plane homography")[1:]
        to = [flat(np.array([[float(v) for v in x.split()] for x in b.strip().splitlines()[:3]])) for b in blocks]
    else:
        to = [tsai(films / f"terrace-tsai-c{i}.xml") for i in range(4)]
    lines = (films / gt).read_text().split("\n")
    _, _, gw, gh, step, first, last = map(int, lines[1].split())
    out = []        # one line per frame, but only every 25th has labels; the others are all -1
    for n, line in enumerate(x for x in lines[2:] if x.strip()):
        spots, row = {}, [int(v) for v in line.split()]
        if set(row) == {-1}:
            continue
        for person, pos in enumerate(row):
            if pos >= 0:
                x, y = (pos % gw + .5) * dims[0] / gw + origin[0], (pos // gw + .5) * dims[1] / gh + origin[1]
                for c in range(4):
                    if (p := to[c](x, y)) is not None:
                        spots.setdefault(f"c{c}", {})[person] = p
        out.append((n / 25, spots))
    return out


def identities(tape, site, films, seen=.2):
    """{track: person}, for tracks that are one person: at least `seen` of its boxes lie on a labelled person and 7 in 10 of
    those on the same one. The rest have no known identity (WILDTRACK only labels the middle of the square)."""
    votes = defaultdict(Counter)
    if site.startswith("wt"):
        folder = DATA / "wildtrack" / ("heldout" if site[2] == "2" else "")
        labels = json.load(open(folder / "labels.json"))
        for cam, track, kind, t, box, _, _ in tape.seen:
            boxes = labels[min(round(t * 2), len(labels) - 1)].get(cam, {}) if abs(t * 2 - round(t * 2)) < .35 else {}
            best = max(((iou(box, b), p) for p, b in boxes.items()), default=(0, None))
            votes[cam, track][best[1] if best[0] > .4 else None] += 1
    else:
        truth = who_is_where(site, films)
        for cam, track, kind, t, box, _, _ in tape.seen:
            when, spots = min(truth, key=lambda v: abs(v[0] - t))
            if abs(when - t) <= .11 and kind == "person":
                tall, foot = box[3] - box[1], F._foot(box)
                near = sorted((math.dist(foot, p), who) for who, p in spots.get(cam, {}).items())
                sure = near and near[0][0] < .25 * tall and (len(near) == 1 or near[1][0] > 1.5 * near[0][0])
                votes[cam, track][near[0][1] if sure else None] += 1
    out = {}
    for k, v in votes.items():
        named = {p: n for p, n in v.items() if p is not None}
        if named and (n := max(named.values())) >= 2 and n >= .7 * sum(named.values()) and n >= seen * sum(v.values()):
            out[k] = max(named, key=named.get)
    return out


def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


def everybody(tape, who):
    """The true score: every known track marked in turn, every known track judged, nothing picked out."""
    ask, close = [], []
    for mark in [k for k, v in tape.tracks.items() if k in who and v["last"] - v["first"] >= F.SHORT and v["look"] is not None]:
        did, m = F.follow(tape, mark), tape.tracks[mark]
        options = [k for k, v in tape.tracks.items() if k in who and k != mark and v["look"] is not None and v["last"] - v["first"] >= .6
                   and not (k[0] == mark[0] and v["first"] <= m["last"] and m["first"] <= v["last"])]
        ask.append({"mark": list(mark), "options": [list(k) for k in options], "did": [[*k, h, p, None] for k, (h, p) in did.items() if k in set(options)]})
        close += [(gap, who[k] == who[mark]) for k, gap in F.close_calls(tape, mark, did).items() if k in who]
    answers = {str(n): [i for i, o in enumerate(q["options"]) if who[tuple(o)] == who[tuple(q["mark"])]] for n, q in enumerate(ask)}
    return F.result(ask, answers), close


def main(folder, sites, films=Path("data/epfl"), seen=.2):
    F.follow = lru_cache(None)(F.follow)        # the ten samples mark many of the same people
    rows, calls = [], []
    for site in sites:
        tape = F.Tape.load(folder / site / "tape.npz")
        who = identities(tape, site, films, seen)
        real, close = everybody(tape, who)
        calls += [(site, *c) for c in close]
        guesses = []
        for seed in range(10):      # ten different samples of 20 people, answered from the truth
            ask = [q for q in F.questions(tape, 20, seed) if tuple(q["mark"]) in who]
            for q in ask:           # a picture of somebody the truth does not name can be judged by nobody
                q["options"] = [o for o in q["options"] if tuple(o) in who]
                q["did"] = [d for d in q["did"] if tuple(d[:2]) in who]
            answers = {str(n): [i for i, o in enumerate(q["options"]) if who[tuple(o)] == who[tuple(q["mark"])]] for n, q in enumerate(ask)}
            guesses.append(F.result(ask, answers))
        w = F.warnings_of(tape)
        rows.append((site, real, guesses, w))
        known = [k for k, v in tape.tracks.items() if v["kind"] == "person" and v["last"] - v["first"] >= F.SHORT]
        print(f"\n{site}: {len(set(who.values()))} people, {len(known)} long tracks, who is known for {sum(k in who for k in known)}")
        for name in ("followed", "number", "asked", "found", "found_or_asked"):
            r = real[name]
            if r["of"]:
                g = [x[name] for x in guesses if x[name]["of"]]
                hit = sum(x["range"][0] <= r["share"] <= x["range"][1] for x in g)
                print(f"  {name:15} true {r['share']:.0%} of {r['of']:4} | 20 people say {np.mean([x['share'] for x in g]):.0%} (lowest {min(x['share'] for x in g):.0%}, highest {max(x['share'] for x in g):.0%}), usual stated range {np.mean([x['range'][0] for x in g]):.0%} to {np.mean([x['range'][1] for x in g]):.0%}, truth inside it {hit}/{len(g)}")
        print("  without labels:", {k: round(v, 3) if isinstance(v, float) else v for k, v in w.items() if k != "changed_tracks"})
    print("\nclose calls, automatic follows by gap to the next best lookalike:")
    for lo, hi in ((-99, 0), (0, 1), (1, 2), (2, 4), (4, 99)):
        v = [good for _, gap, good in calls if lo <= gap < hi]
        print(f"  gap {lo} to {hi}: {len(v)} follows, {np.mean(v) if v else float('nan'):.0%} right")
    return rows


def config(folder, site):
    """The site's cameras.json, as somebody would have it. EPFL gives no positions: 6 m apart, about right for both."""
    if site.startswith("wt"):
        src = DATA / "wildtrack/heldout/cameras.json" if site[2] == "2" else Path("demo/cameras.json")
        c = json.loads(src.read_text(encoding="utf-8"))
        for x in c["cameras"]:
            x["source"] = str((src.parent / x["source"]).resolve())
            if site.endswith("u"):
                x.pop("homography", None), x.pop("ground_points", None)
    else:
        c = {"guessed": True, "neighbours": 3, "cameras": [{"id": f"c{i}", "lat": 0.0, "lon": i * 6 / 111_195, "source": str((DATA / f"epfl/{site}-c{i}.avi").resolve())} for i in range(4)]}
    p = folder / site / "cameras.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(c, indent=1), encoding="utf-8")
    return p


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--strict"]
    if args[0] == "record":
        for site in args[2:]:
            tape = F.record(config(Path(args[1]), site), Path(args[1]) / site, None if site.startswith("wt") else 100)
            print(site, len(tape.tracks), "tracks, faults:", tape.info["faults"])
    else:
        main(Path(args[0]), args[1:], DATA / "epfl", .4 if "--strict" in sys.argv else .2)
