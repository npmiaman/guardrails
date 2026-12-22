"""Blind-gap handoff test on SYNTHETIC multi-camera video (NVIDIA PhysicalAI-SmartSpaces scene_070, 7 cameras that never overlap).

Every person is marked once (the first time the system has a track on them). We then replay the run and ask, for each later
reappearance after >= 2 s unseen by every camera ("event"), whether the case ended up on the right person's track there.
Detections and embeddings are cached (data/gaps/dets.npz) so rescoring takes seconds; --fresh redoes detection (run it once,
in the background). Nothing is tuned here: thresholds 0.8/0.9/0.97 are fixed in advance, the guardrails/ code is used as is.
usage: gap_e2e.py [--fresh] [--steps N] [--nocal]   (--nocal: no camera calibration, so only look + travel time)
"""
import hashlib, json, math, os, sys, time
from collections import Counter, defaultdict
import numpy as np
sys.path[:0] = [".", "eval"]
import cache
import guardrails.mesh as meshmod
from guardrails.engine import CALIBRATION, Engine
from guardrails.mesh import Mesh, Transit

DIR = "data/gaps"
CACHE = f"{DIR}/dets.npz"
STEPS = int(sys.argv[sys.argv.index("--steps") + 1]) if "--steps" in sys.argv else None
NOCAL = "--nocal" in sys.argv
MIN_GAP, IOU, BINS = 2.0, 0.3, [(2, 5), (5, 10), (10, 30), (30, 1e9)]
labels = [{int(p): v for p, v in fr.items()} for fr in json.load(open(f"{DIR}/labels.json"))]
if STEPS: labels = labels[:STEPS]
CONFIG = f"{DIR}/cameras.json"
if NOCAL:
    c = json.load(open(CONFIG))
    for cam in c["cameras"]: cam.pop("homography", None)
    CONFIG = f"{DIR}/cameras_nocal.json"; json.dump(c, open(CONFIG, "w"))
cached = cache.load_looks(CACHE) if os.path.exists(CACHE) and "--fresh" not in sys.argv else None
dets, embs = cached or ([], {})


def build_log():
    eng = Engine(CONFIG, step_s=0.5, realtime=False)
    detect, embed, calls, log, boxes = eng.detector, eng.embed, iter(list(dets)), [], []
    def det(frame):
        if cached: return next(calls)
        dets.append(detect(frame)); return dets[-1]
    def emb(kind, crops):
        keys = [(kind, c.shape, hashlib.md5(c.tobytes()).digest()) for c in crops]
        new = [i for i, k in enumerate(keys) if k not in embs]
        if new: embs.update(zip([keys[i] for i in new], embed(kind, [crops[i] for i in new])))
        return [embs[k] for k in keys]
    eng.detector, eng.embed = det, emb
    eng.mesh.observe = lambda *a: log.append((*a[:6], dict(a[6])))
    process = eng._process
    def spy(cam, frame, found):
        boxes.extend((cam.id, round(eng.t, 2), d["id"], d["box"]) for d in found)
        return process(cam, frame, found)
    eng._process = spy
    t0 = time.time()
    for i in range(len(labels)):
        eng.step(); eng.t += eng.step_s
        if not cached and i % 50 == 0: print(f"step {i}/{len(labels)} {time.time() - t0:.0f}s", flush=True)
    if not cached:
        print(f"{(time.time() - t0) / max(len(dets), 1) * 1000:.0f} ms per camera frame")
        cache.save_looks(CACHE, dets, embs)
    return log, boxes, eng.graph, eng.mesh.site


def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    i = max(w, 0) * max(h, 0)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def identities(boxes):
    """(cam, track) -> person, by majority of frames where the track's box overlaps a labelled person (IoU >= 0.3)."""
    votes, n = defaultdict(Counter), Counter()
    for cam, t, tid, box in boxes:
        n[cam, tid] += 1
        i = round(t / 0.5)
        best = max(((iou(box, g[:4]), p) for p, v in labels[i].items() for c, g in v.items() if c == cam), default=(0, None))
        if best[0] >= IOU: votes[cam, tid][best[1]] += 1
    return {k: v.most_common(1)[0][0] for k, v in votes.items() if v.most_common(1)[0][1] * 2 >= n[k]}


def events(mark_step):
    """Reappearances after >= MIN_GAP s unseen by every camera, after the person was marked.
    {person: [(gap_s, t_back, t_end, cams_back, same_camera)]}"""
    vis = defaultdict(dict)
    for i, fr in enumerate(labels):
        for p, v in fr.items(): vis[int(p)][i] = set(v)
    out = defaultdict(list)
    for p, s in vis.items():
        ts = sorted(s)
        for a, b in zip(ts, ts[1:]):
            if (b - a - 1) * 0.5 < MIN_GAP or a < mark_step.get(p, 1e9): continue
            end = b
            while end + 1 in s and s[end + 1] & s[b]: end += 1
            out[p].append(((b - a - 1) * 0.5, b * 0.5, end * 0.5, s[b], bool(s[a] & s[b])))
    return out


def replay(log, graph, site, auto, who, ident, operator=False, appearance=False):
    """Run one marked person through the whole log; return their trail, per-step claims and shortlists."""
    steps = defaultdict(list)
    for a in log: steps[round(a[4], 2)].append(a)
    if appearance:   # no map position, no travel time: look only (every candidate equally likely to turn up anywhere)
        keep, meshmod.position_ratio = meshmod.position_ratio, lambda case, path: None
        class Flat(Transit):
            def density(self, a, b, dt): return 1.0 if dt >= 0 else 0.0
        class App(Mesh):
            def rate(self, cam, kind, t): return 1.0
        m = App({k: Flat(graph, graph, k) for k in CALIBRATION}, CALIBRATION, auto=auto, site=site)
    else:
        m = Mesh({k: Transit(graph, graph, k) for k in CALIBRATION}, CALIBRATION, auto=auto, site=site)
    case, claims, shortlist = None, [], []
    try:
        for t in sorted(steps):
            for x in steps[t]:
                if x is who: case = m.open_case(*x[:6], "eval", x[6])
                else: m.observe(*x)
            if case is None or t <= who[4]: continue
            if operator:   # an operator who always picks the right track when it is on the shortlist
                top = m.suggestions(case)
                shortlist.append((t, [(c, k) for c, k, _ in top]))
                for c, k, _ in top:
                    if ident.get((c, k)) == ident[who[0], who[1]]: m.accept(case.id, c, k, human=True); break
            claims.append((t, [(h["cam"], h["track"]) for h in case.trail if h["last"] >= t - 1e-6]))
    finally:
        if appearance: meshmod.position_ratio = keep
    return case, claims, shortlist


def outcome(case, ev, p, ident):
    gap, t0, t1, cams, _ = ev
    right = wrong = False
    for h in case.trail:
        if h["last"] >= t0 and h["first"] <= t1 and h["cam"] in cams:
            if ident.get((h["cam"], h["track"])) == p: right = True
            else: wrong = True
    return "right" if right else "wrong" if wrong else "missed"


def untracked(ev, p, ident, tracks):
    return not any(ident.get(k) == p and k[0] in ev[3] and f <= ev[2] and l >= ev[1] for k, (f, l) in tracks.items())


def pct(a, b): return f"{a / b:6.1%}" if b else "   -  "


def score(log, tracks, ident, graph, site, name, auto=None, operator=False, appearance=False):
    marks = {}
    for a in log:
        p = ident.get((a[0], a[1]))
        if p is not None and a[2] == "person": marks.setdefault(p, a)
    ev = events({p: round(a[4] / 0.5) for p, a in marks.items()})
    res, wrongs, decisions, claim_n, claim_bad, top1, shortn = defaultdict(Counter), 0, 0, 0, 0, 0, 0
    for p, a in marks.items():
        case, claims, shortlist = replay(log, graph, site, 1.1 if operator else auto, a, ident, operator, appearance)
        for e in ev.get(p, []):
            b = next(i for i, (lo, hi) in enumerate(BINS) if lo <= e[0] < hi)
            o = outcome(case, e, p, ident)
            if o == "missed" and untracked(e, p, ident, tracks): o = "missed:untracked"
            for k in (b, "all"): res[k][o] += 1
            if operator:   # top-3 hit and rank: was the right track ever the first suggestion during the event?
                for t, top in shortlist:
                    if e[1] <= t <= e[2] + 1e-6 and top:
                        shortn += 1; top1 += ident.get(top[0]) == p
        for h in case.trail[1:]:
            decisions += 1; wrongs += ident.get((h["cam"], h["track"])) != p
        for t, ks in claims:
            for k in ks: claim_n += 1; claim_bad += ident.get(k) != p
    print(f"\n== {name} ({len(marks)} people marked, {sum(res['all'].values())} events)")
    print(f"{'gap':>9} {'events':>6} | {'right':>13} {'wrong':>13} {'missed':>13} (of which never tracked)")
    for k, lab in [(i, f"{lo}-{'' if hi > 1e8 else hi}s" if hi < 1e8 else f"{lo}s+") for i, (lo, hi) in enumerate(BINS)] + [("all", "all")]:
        r = res[k]; n = sum(r.values()); ms = r["missed"] + r["missed:untracked"]
        print(f"{lab:>9} {n:6d} | {r['right']:4d} {pct(r['right'], n)} {r['wrong']:4d} {pct(r['wrong'], n)} {ms:4d} {pct(ms, n)} ({r['missed:untracked']})")
    if operator:
        print(f"first suggestion was right on {pct(top1, shortn)} of shortlisted moments; an event counts 'right' if the true track was in the top 3")
    else:
        print(f"wrong person claimed: {wrongs}/{decisions} handoffs added to a case ({pct(wrongs, decisions)}); "
              f"{claim_bad}/{claim_n} followed-track moments on the wrong person ({pct(claim_bad, claim_n)})")


if __name__ == "__main__":
    log, boxes, graph, site = build_log()
    ident = identities(boxes)
    tracks = defaultdict(lambda: [1e9, -1])
    for cam, t, tid, _ in boxes: r = tracks[cam, tid]; r[0], r[1] = min(r[0], t), max(r[1], t)
    print(f"{len(log)} observations, {len(tracks)} tracks, {len(ident)} matched to a labelled person, {len(labels)} steps, site cameras {sorted(site)}")
    for auto in (0.8, 0.9, 0.97):
        score(log, tracks, ident, graph, site, f"mesh, auto >= {auto}", auto)
    score(log, tracks, ident, graph, site, "mesh, operator shortlist (top 3, oracle picks)", operator=True)
    for auto in (0.8, 0.9, 0.97):
        score(log, tracks, ident, graph, site, f"APPEARANCE ONLY, auto >= {auto}", auto, appearance=True)
    score(log, tracks, ident, graph, site, "APPEARANCE ONLY, operator shortlist", operator=True, appearance=True)
