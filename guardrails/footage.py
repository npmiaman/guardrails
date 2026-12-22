"""How well does the system do on cameras nobody has labelled? Behind check_footage.py, see specs/footage.md.

1. `record` runs the real engine over the recordings and keeps what it saw.
2. `warnings_of` counts mistakes that show without knowing who is who.
3. `everything` picks what to ask a human: who is the same person or vehicle, whether one number stayed on one of them, and whom it
   missed in a picture. The page never shows what the system thought of a match, so the answer is not led by it.
4. `result` compares those answers with what the system did.
"""
import json
import math
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .calibration import load as load_calibration
from .mesh import Mesh, Transit, build_graph

VIDEOS = {".mp4", ".avi", ".mkv", ".mov", ".m4v", ".ts", ".webm"}
SHORT = 2.0         # s, tracks shorter than this are not asked about
SHOTS, PICTURES = 1.0, 8        # s between saved pictures of a track; how many of them are kept
STILLS = 3          # whole pictures kept from each camera, to ask whom it missed
LONG = 4.0          # s, tracks at least this long are asked about on their own: a number moves on to somebody else over time
OPTIONS = 8         # people offered per question
SEARCH = 200        # more people looked at to find some whom it followed by itself
FEW = 10            # fewer people than this behind a figure: no verdict


# ---------------------------------------------------------------- 1. record

def config_for(folder):
    """The folder's cameras.json. Without one, every video in it is a camera and the distances are guessed."""
    folder = Path(folder)
    path = folder if folder.suffix == ".json" else folder / "cameras.json"
    if path.exists():
        return path
    videos = sorted(p for p in folder.iterdir() if p.suffix.lower() in VIDEOS)
    if len(videos) < 2:
        raise SystemExit(f"{folder} needs at least two videos from cameras that recorded at the same time")
    # In a row, 30 m apart, at a made-up place. Good enough to test with: distance is only a hint about walking time.
    cameras = [{"id": p.stem, "lat": 0.0, "lon": round(i * 30 / 111_195, 7), "source": p.name} for i, p in enumerate(videos)]
    path.write_text(json.dumps({"_note": "Made by check_footage.py. The positions are GUESSED: 30 m apart. Put in the real lat and lon, see specs/system.md",
                                "guessed": True, "neighbours": len(videos) - 1, "cameras": cameras}, indent=1), encoding="utf-8")
    return path


def record(config, out, seconds=None, say=print):
    """Run the engine as it is, at full speed. Returns a Tape and saves it in `out`."""
    from .engine import Engine, big_enough
    e = Engine(config, realtime=False)
    out.mkdir(parents=True, exist_ok=True)
    e.audit = out / "audit.log"
    e.detector.load(), e.embed.load()
    e.background = ThreadPoolExecutor(1)
    seen, told, paths, shots = [], [], defaultdict(dict), defaultdict(list)
    size, counted, frames, stills = {}, defaultdict(lambda: [0, 0]), defaultdict(list), defaultdict(list)
    place, process = e._place, e._process

    def counting(cam, frame, raw):
        size[cam.id] = frame.shape[1], frame.shape[0]
        frames[cam.id].append(float(frame[::16, ::16].mean()))
        for kind, _, box, *_ in raw:
            counted[cam.id, kind][0] += 1
            counted[cam.id, kind][1] += big_enough(box)
        if len(stills[cam.id]) < STILLS and e.t >= end * (len(stills[cam.id]) + .5) / STILLS:
            small = cv2.resize(frame, None, fx=(r := min(1, 1600 / frame.shape[1])), fy=r, interpolation=cv2.INTER_AREA)
            stills[cam.id].append((e.t, cv2.imencode(".jpg", small)[1].tobytes()))
        return place(cam, frame, raw)

    def watching(cam, frame, found):
        for d in found:
            key = cam.id, int(d["id"])
            seen.append((*key, d["kind"], e.t, [int(v) for v in d["box"]], d["emb"], d["ground"]))
            if not shots[key] or e.t - shots[key][-1][0] >= SHOTS:
                h, w = d["crop"].shape[:2]
                small = cv2.resize(d["crop"], (max(1, round(w * 220 / h)), 220)) if h > 220 else d["crop"]
                shots[key].append((round(e.t, 1), h * w, cv2.imencode(".jpg", small)[1].tobytes()))
        process(cam, frame, found)

    def observe(cam, track, kind, first, t, emb, path=None):
        told.append((cam, int(track), kind, float(first), float(t), emb))
        paths[cam, int(track)].update(path or {})
    e._place, e._process, e.mesh.observe = counting, watching, observe
    length = min(c.cap.get(cv2.CAP_PROP_FRAME_COUNT) / c.fps for c in e.cameras.values())
    end, shown = min(length, seconds or length), 0
    while e.t < end and not all(c.done for c in e.cameras.values()):
        e.step()
        e.t += e.step_s
        if e.t - shown >= 10:
            shown = e.t
            say(f"  {e.t:.0f} of {end:.0f} s")
    e.background.shutdown()
    folder = out / "pictures"
    folder.mkdir(exist_ok=True)
    names = {}
    for (cam, track), all_ in shots.items():       # the clearest one of each part of the track
        parts = [all_[i * len(all_) // PICTURES:(i + 1) * len(all_) // PICTURES] for i in range(PICTURES)]
        names[cam, track] = []
        for t, _, jpeg in (max(p, key=lambda s: s[1]) for p in parts if p):
            name = f"{len(names)}_{len(names[cam, track])}.jpg"
            (folder / name).write_bytes(jpeg)
            names[cam, track].append([t, name])
    whole = []
    for n, (cam, t, jpeg) in enumerate((cam, *s) for cam, all_ in stills.items() for s in all_):
        (folder / f"still_{n}.jpg").write_bytes(jpeg)
        whole.append([cam, t, f"still_{n}.jpg"])
    info = {"stills": whole, "cameras": [{"id": c.id, "size": size.get(c.id), "fps": round(c.fps, 1), "length": round(c.cap.get(cv2.CAP_PROP_FRAME_COUNT) / c.fps, 1),
                         "mapped": c.ground.H is not None, "people": counted[c.id, "person"][0], "big": counted[c.id, "person"][1],
                         "vehicles": counted[c.id, "vehicle"][0], "big_vehicles": counted[c.id, "vehicle"][1],
                         "light": round(float(np.mean(frames[c.id])), 1) if frames[c.id] else None} for c in e.cameras.values()],
            "graph": e.graph, "seconds": round(e.t, 1), "step": e.step_s, "faults": list(e.faults.values()),
            "guessed": bool(json.loads(Path(config).read_text(encoding="utf-8")).get("guessed"))}
    tape = Tape(info, seen, told, paths, names)
    tape.save(out / "tape.npz")
    return tape


class Tape:
    """What the engine saw. seen: (cam, track, kind, t, box, look, ground), one per detection.
    told: (cam, track, kind, first, t, average look), what the mesh was told."""

    def __init__(self, info, seen, told, paths, pictures):
        self.info, self.seen, self.told, self.paths, self.pictures = info, seen, told, paths, pictures
        self.graph = info["graph"]
        self.site = [c["id"] for c in info["cameras"] if c["mapped"]]
        self.tracks = {}
        for cam, track, kind, t, box, _, _ in seen:
            k = self.tracks.setdefault((cam, track), {"kind": kind, "first": t, "last": t, "start": box, "end": box, "n": 0, "look": None})
            k.update(last=t, end=box, n=k["n"] + 1)
        for cam, track, _, _, _, look in told:
            if look is not None and (cam, track) in self.tracks:
                self.tracks[cam, track]["look"] = look
        self._steps = {}

    def steps(self, kind):
        """What the mesh was told, with the ground path as it was then."""
        if kind not in self._steps:
            order = {k: sorted(p) for k, p in self.paths.items()}
            self._steps[kind] = [(c, i, k, f, t, look, {x: self.paths[c, i][x] for x in order.get((c, i), ()) if x <= t + 1e-6})
                                 for c, i, k, f, t, look in self.told if k == kind]
        return self._steps[kind]

    def save(self, file):
        looks, at = [], lambda v: -1 if v is None else (looks.append(v), len(looks) - 1)[1]
        rows = {"seen": [[c, i, k, t, b, at(e), g] for c, i, k, t, b, e, g in self.seen], "told": [[c, i, k, f, t, at(e)] for c, i, k, f, t, e in self.told],
                "paths": [[c, i, [[t, *map(float, p)] for t, p in v.items() if p]] for (c, i), v in self.paths.items()],
                "pictures": [[c, i, v] for (c, i), v in self.pictures.items()], "info": self.info}
        np.savez(file, looks=np.array(looks, np.float32), rows=np.array(json.dumps(rows)))

    @classmethod
    def load(cls, file):
        d = np.load(file, allow_pickle=False)       # plain numbers and text: opening one cannot run code
        r, looks = json.loads(str(d["rows"])), d["looks"]
        look = lambda n: None if n < 0 else looks[n]
        return cls(r["info"], [(c, i, k, t, b, look(e), g) for c, i, k, t, b, e, g in r["seen"]], [(c, i, k, f, t, look(e)) for c, i, k, f, t, e in r["told"]],
                   defaultdict(dict, {(c, i): {t: tuple(p) for t, *p in v} for c, i, v in r["paths"]}), {(c, i): v for c, i, v in r["pictures"]})


# ---------------------------------------------------------------- what the system does with a marked person

def follow(tape, mark, auto=0.9):
    """Mark this track once it is 2 s old, let the mesh work, and return {other track: (what it did, how sure)}.
    "number": the shared ground tracker gave both one number. "followed": by itself. "asked": it would have asked the operator."""
    kind, calibration = tape.tracks[mark]["kind"], load_calibration()
    mesh = Mesh({k: Transit(tape.graph, tape.graph, k) for k in calibration}, calibration, auto=auto, site=tape.site)
    steps = tape.steps(kind)
    mine = [n for n, s in enumerate(steps) if s[:2] == mark]
    if not mine:
        return {}
    start = next((n for n in mine if steps[n][4] - steps[n][3] >= SHORT), mine[-1])
    case, asked, now = None, {}, None
    for n, step in enumerate(steps):
        if case and step[4] != now:
            for cam, track, c in mesh.suggestions(case):
                asked[cam, track] = max(asked.get((cam, track), 0), c["p"])
            mesh.tick(step[4])
        now = step[4]
        if n == start:
            case = mesh.open_case(*step[:6], "check", step[6])
        else:
            mesh.observe(*step)
    for cam, track, c in mesh.suggestions(case):
        asked[cam, track] = max(asked.get((cam, track), 0), c["p"])
    did = {k: ("asked", p) for k, p in asked.items()}
    for h in case.trail[1:]:
        same = any(e["action"] == "same_track" and (e["cam"], e["track"]) == (h["cam"], h["track"]) for e in mesh.events)
        did[h["cam"], h["track"]] = ("number" if same else "followed", h["p"])
    did.pop(mark, None)
    return did


# ---------------------------------------------------------------- 2. mistakes that show without labels

def warnings_of(tape, kind="person"):
    """Counts of things that should not happen. Which of them mean something was tested in eval/prove_footage.py."""
    slope, offset = load_calibration()[kind]
    people = {k: v for k, v in tape.tracks.items() if v["kind"] == kind}
    long = {k: v for k, v in people.items() if v["last"] - v["first"] >= SHORT}
    out = {"people_tracks": len(people), "long_tracks": len(long)}
    # one number ends and another begins on the same spot
    sizes = {c["id"]: c["size"] for c in tape.info["cameras"]}
    broken, by_cam = 0, defaultdict(list)
    for (cam, i), v in people.items():
        by_cam[cam].append(v)
    for cam, all_ in by_cam.items():
        w = sizes[cam][0]
        for a in all_:
            inside = a["end"][0] > 0.02 * w and a["end"][2] < 0.98 * w and a["last"] < tape.info["seconds"] - 2
            tall = a["end"][3] - a["end"][1]
            broken += inside and any(0 < b["first"] - a["last"] <= 2 and math.dist(_foot(a["end"]), _foot(b["start"])) < 0.5 * tall
                                     and 0.7 < (b["start"][3] - b["start"][1]) / tall < 1.4 for b in all_)
    out["broken"] = broken / max(len(people), 1)
    # one number, but the clothes change
    looks = defaultdict(list)
    for cam, i, k, t, _, look, _ in tape.seen:
        if k == kind and look is not None:
            looks[cam, i].append(look)
    checked = [k for k in long if len(looks[k]) >= 8]
    changed = []
    for k in checked:
        n = max(3, len(looks[k]) * 2 // 5)
        a, b = (np.mean(v, 0) for v in (looks[k][:n], looks[k][-n:]))
        if slope * float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)) + offset < 0:
            changed.append(k)
    out["changed"], out["changed_tracks"] = len(changed) / max(len(checked), 1), [list(k) for k in changed]
    # one number in two mapped cameras, at two places
    spots, apart = defaultdict(dict), defaultdict(list)
    for cam, i, k, t, _, _, ground in tape.seen:
        if ground and k == kind:
            spots[i, t][cam] = ground
    for (i, _), at in spots.items():
        for a in at:
            apart[i] += [math.dist(at[a][:2], at[b][:2]) for b in at if a < b]
    gaps = [float(np.median(v)) for v in apart.values() if len(v) >= 3]
    out["shared_numbers"], out["apart_m"] = len(gaps), round(float(np.median(gaps)), 2) if gaps else None
    return out


def _foot(box):
    return (box[0] + box[2]) / 2, box[3]


def close_calls(tape, mark, did):
    """Tracks followed by itself although someone else in view looked about as much like the marked person: {track: gap}.
    The gap is in log odds: 0 means both looked equally alike."""
    slope, _ = load_calibration()["person"]
    look, out = tape.tracks[mark]["look"], {}
    for key, (how, _) in did.items():
        k = tape.tracks.get(key)
        if how != "followed" or look is None or k is None or k["look"] is None:
            continue
        rivals = [slope * float(look @ v["look"]) for o, v in tape.tracks.items() if o[0] == key[0] and o != key and o != mark and v["look"] is not None
                  and v["kind"] == "person" and v["first"] <= k["first"] + 5 and v["last"] >= k["first"]]
        if rivals:
            out[key] = slope * float(look @ k["look"]) - max(rivals)
    return out


# ---------------------------------------------------------------- 3. questions for a human

def questions(tape, people=20, seed=0, kind="person"):
    """Random people (or vehicles), each with the tracks the system linked to them and the ones that look most like them, in random order.
    After those, at least FEW more (if there are) whom it followed by itself: that is rare, and the mistake that matters most."""
    rng, ask = random.Random(seed), []
    usable = [k for k, v in tape.tracks.items() if v["kind"] == kind and v["last"] - v["first"] >= SHORT and v["look"] is not None and tape.pictures.get(k)]
    by_cam = defaultdict(list)
    for k in sorted(usable):
        by_cam[k[0]].append(k)
    for v in by_cam.values():
        rng.shuffle(v)
    marks = [v[i] for i in range(max(map(len, by_cam.values()), default=0)) for v in by_cam.values() if i < len(v)]     # every camera in turn
    followed = 0
    for n, mark in enumerate(marks[:people + (SEARCH if kind == "person" else 0)]):       # vehicles are never followed by itself
        if n >= people and followed >= max(FEW, people // 2):
            break
        did = follow(tape, mark)
        m = tape.tracks[mark]
        free = [k for k, v in tape.tracks.items() if k != mark and v["kind"] == kind and v["look"] is not None and tape.pictures.get(k)
                and v["last"] - v["first"] >= 0.6 and not (k[0] == mark[0] and v["first"] <= m["last"] and m["first"] <= v["last"])]
        alone = any(did[k][0] == "followed" for k in free if k in did)
        followed += alone
        if n >= people and not alone:
            continue
        # its own links by lot, not the best looking ones: those are right more often, and would flatter it
        linked = [k for k in free if k in did]
        options = rng.sample(linked, min(len(linked), OPTIONS - 2))
        rest = sorted((k for k in free if k not in did), key=lambda k: float(m["look"] @ tape.tracks[k]["look"]), reverse=True)
        options += rest[:OPTIONS - len(options)]
        rng.shuffle(options)
        if options:
            near = close_calls(tape, mark, did)
            both = lambda k: min(m["last"], tape.tracks[k]["last"]) - max(m["first"], tape.tracks[k]["first"])
            ask.append({"mark": list(mark), "extra": n >= people, "options": [list(k) for k in options],
                        # in view of both cameras for 1 s or more, and the map does not say so
                        "together": [i for i, k in enumerate(options) if k[0] != mark[0] and both(k) >= 1 and not {k[0], mark[0]} <= set(tape.site)],
                        "did": [[*k, how, round(p, 3), None if k not in near else round(near[k], 2)] for k, (how, p) in did.items() if k in set(options)]})
    return ask


def everything(tape, people=20, seed=0):
    """All that is asked: people, half as many vehicles, single tracks of both, and whole pictures."""
    ask = questions(tape, people, seed) + [{"kind": "vehicle", **q} for q in questions(tape, people // 2, seed, "vehicle")]
    rng = random.Random(seed)
    for kind in ("person", "vehicle"):      # by lot, or the share of good ones would say nothing about the rest
        long = sorted(k for k, v in tape.tracks.items() if v["kind"] == kind and v["last"] - v["first"] >= LONG and len(tape.pictures.get(k, ())) > 1)
        ask += [{"type": "one", "kind": kind, "track": list(k)} for k in rng.sample(long, min(people // 2, len(long)))]
    at = defaultdict(list)
    for cam, i, kind, t, box, _, _ in tape.seen:
        at[cam, round(t, 3)].append([kind, *box])
    sizes = {c["id"]: c["size"] for c in tape.info["cameras"]}
    ask += [{"type": "missed", "cam": cam, "t": t, "picture": name, "size": sizes[cam], "boxes": at[cam, round(t, 3)]} for cam, t, name in tape.info.get("stills", ())]
    return ask


# ---------------------------------------------------------------- 4. the score

def margin(share, n, z=1.96):
    """95% range of a share seen in n independent cases (Wilson)."""
    if not n:
        return 0.0, 1.0
    mid, half = (share + z * z / 2 / n) / (1 + z * z / n), z / (1 + z * z / n) * math.sqrt(share * (1 - share) / n + z * z / 4 / n / n)
    return max(mid - half, 0.0), min(mid + half, 1.0)


def result(ask, answers):
    """The score for people, and under "vehicle", "one" and "missed" that of the other questions. See `_again` for the answers.
    one: [pictures that show somebody else]. missed: [x, y, kind] for each one without a box, places from 0 to 1, and
    ["box", number] for a box with nothing in it or a second box on the same one."""
    get = lambda n: answers.get(str(n), answers.get(n))
    pick = lambda want: [(q, get(n)) for n, q in enumerate(ask) if want(q)]
    split = lambda pairs: _again([q for q, _ in pairs], {n: a for n, (_, a) in enumerate(pairs)})
    out = split(pick(lambda q: "type" not in q and q.get("kind", "person") == "person"))
    out["vehicle"] = split(pick(lambda q: "type" not in q and q.get("kind") == "vehicle"))
    out["one"], out["missed"] = {}, {}
    for kind in ("person", "vehicle"):
        a = [a for _, a in pick(lambda q: q.get("type") == "one" and q["kind"] == kind) if a is not None]
        good = sum(not x for x in a)
        out["one"][kind] = {"right": good, "of": len(a), "share": good / len(a) if a else None, "range": margin(good / len(a), len(a)) if a else None}
        stills = [(q, a) for q, a in pick(lambda q: q.get("type") == "missed") if a is not None]
        cams, wrong = defaultdict(lambda: [0, 0]), 0        # found and missed, by camera
        for q, a in stills:
            bad = {x[1] for x in a if x[0] == "box" and q["boxes"][x[1]][0] == kind}
            wrong += len(bad)
            cams[q["cam"]][0] += sum(b[0] == kind for b in q["boxes"]) - len(bad)
            cams[q["cam"]][1] += sum(x[-1] == kind for x in a)
        found, lost = (sum(v[i] for v in cams.values()) for i in (0, 1))
        out["missed"][kind] = {"wrong": wrong, "found": found, "of": found + lost, "share": found / (found + lost) if found + lost else None, "pictures": len(stills), "cameras": dict(cams)}
    out["all"] = [sum(get(n) is not None for n in range(len(ask))), len(ask)]
    return out


def _again(ask, answers):
    """answers: {question number: [chosen option numbers]}; None if the human could not tell, which is left out.
    n counts people, not pictures, because one person's matches go right or wrong together."""
    tally = {k: [0, 0, set()] for k in ("followed", "number", "asked", "found", "found_or_asked")}

    def add(name, person, good):
        tally[name][0] += bool(good)
        tally[name][1] += 1
        tally[name][2].add(person)
    done, together, alike = 0, defaultdict(set), [0, 0]
    for n, q in enumerate(ask):
        picked = answers.get(str(n), answers.get(n))
        if picked is None:
            continue
        done += 1
        did, same = {(c, t): how for c, t, how, *_ in q["did"]}, {tuple(q["options"][i]) for i in picked}
        for key, how in did.items():
            add(how, n, key in same)
        for i in set(q.get("together", ())) & set(picked):
            together[tuple(sorted((q["mark"][0], q["options"][i][0])))].add(n)
        for c, t, how, _, gap in q["did"]:
            if how == "followed" and gap is not None and gap < 0:
                alike = [alike[0] + ((c, t) in same), alike[1] + 1]
        for key in same if not q.get("extra") else ():      # picked because it was linked, so it says nothing about what is missed
            add("found", n, did.get(key) in ("followed", "number"))
            add("found_or_asked", n, key in did)
    out = {"answered": done, "people": len(ask), "together": sorted([a, b, len(v)] for (a, b), v in together.items()),
           "lookalikes": alike}
    for name, (good, total, who) in tally.items():
        share = good / total if total else None
        out[name] = {"right": good, "of": total, "people": len(who), "share": share, "range": margin(share or 0, len(who)) if total else None}
    return out


def verdict(r, info=None):
    """What to do with it, in plain words."""
    out = []
    f, a, both = r["followed"], r["asked"], r["found_or_asked"]
    names = {"person": "people", "vehicle": "vehicles"}
    if f["people"] < FEW:
        out.append(f"Too few automatic follows ({f['of']}, of {f['people']} people) to say how often they are right. Use longer or busier film, or answer for more people.")
    elif f["range"][1] < 0.9:
        out.append('It follows the wrong person too often here. Turn following by itself off: put "auto": 1.1 in cameras.json. It then asks you every time.')
    elif f["range"][0] < 0.9:
        out.append("Automatic follows were mostly right here, but not surely 9 in 10. Check each one.")
    else:
        out.append("Automatic follows can be trusted on these cameras: at least 9 in 10 were right.")
    if a["people"] >= FEW and a["share"] < 0.25:
        out.append("Most of its questions were about the wrong person, so expect to answer No often.")
    if both["people"] >= FEW and both["share"] < 0.5:      # the true share is lower still, see specs/footage.md
        out.append("It misses more than half of the times someone appears again. Do not rely on it to notice them.")
    pairs = r.get("together", ())
    if sum(n for *_, n in pairs) >= 2:          # one could be a slip of the finger
        names = ", ".join(f"{a_} and {b_}" for a_, b_, _ in pairs)
        out.append(f"These cameras show the same place: {names}. You found the same person in both at the same moment. The system thinks they are a walk apart, so it cannot link them. Map them, see specs/system.md")
    if (v := r.get("vehicle")) and v["asked"]["people"] >= FEW and v["asked"]["share"] < 0.25:
        out.append("Most of its questions about vehicles were about the wrong one. Expect to answer No often.")
    for kind, v in r.get("one", {}).items():
        if v["of"] >= FEW and v["range"][1] < 0.95:
            out.append(f"{v['of'] - v['right']} of {v['of']} numbers moved from one {'person' if kind == 'person' else 'vehicle'} to another. Look at the picture, not at the number.")
    for kind, v in r.get("missed", {}).items():
        for cam, (found, lost) in sorted(v["cameras"].items()):
            if lost >= 3 and lost > found:
                out.append(f"{cam}: it missed more {names[kind]} than it found in the pictures you checked. Following will often fail there.")
    right, of = r.get("lookalikes", (0, 0))
    if of > right:
        out.append(f"{of - right} wrong automatic follow(s) happened while somebody else in view looked even more like the marked person.")
    for c in (info or {}).get("cameras", ()):
        if c["people"] >= 20 and c["big"] / c["people"] < 0.5:
            out.append(f"{c['id']}: {1 - c['big'] / c['people']:.0%} of the people are too small to recognise (under 64 pixels tall). Zoom in, move it closer or record in higher resolution.")
        if c["light"] is not None and c["light"] < 40:
            out.append(f"{c['id']} is very dark, so clothes look alike.")
    if (info or {}).get("guessed"):
        out.append("The distances between the cameras are guessed. Put the real positions in cameras.json for a fair test.")
    return out
