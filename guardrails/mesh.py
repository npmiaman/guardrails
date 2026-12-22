"""Camera mesh: geo-linked nodes and probabilistic handoff of a marked target.

For a target last seen at camera A, every new track j at camera B gets a weight

    w_j = P(look | same) / P(look | stranger)  *  P(arrive at B after dt | left A) / stranger rate at B

Where both cameras are calibrated to the ground, the second factor becomes "is j standing where the
target is (or could have walked to)" instead of travel time. That is what holds on to someone in a crowd.

w_j competes with "target has not reappeared yet" (weight 1). We follow automatically only when
one candidate's share is >= auto; between suggest and auto a human decides. Pure logic, no video.
"""
import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

SPEED = {"person": (1.4, 0.45), "vehicle": (8.0, 0.8)}  # median m/s, spread of log speed
SHIFT = 2.0        # s, keeps log(dt) finite for overlapping views
CROWD = 0.1        # strangers per square metre to assume when matching by position
SURPRISE = 0.05    # share of trips that take an unusual time
SAME_PRIOR = math.log(0.1)  # before looking, how likely two candidates are one person (log odds)
SETTLE = 5.0       # s, age of a track at which its look is a fair average. A mark made earlier improves until then
HORIZON = 600.0    # s, how long after the last sighting a reappearance is considered


def haversine_m(a, b):
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6_371_000 * math.asin(math.sqrt(h))


def build_graph(cameras, k=3, max_link_m=800, links=()):
    """Link each camera to its k nearest within max_link_m (symmetric).

    `links` = explicit [a, b, road_distance_m], for when roads differ from straight lines.
    """
    pos = {c["id"]: (c["lat"], c["lon"]) for c in cameras}
    graph = {cid: {} for cid in pos}
    for cid in pos:
        for d, o in sorted((haversine_m(pos[cid], pos[o]), o) for o in pos if o != cid)[:k]:
            if d <= max_link_m:
                graph[cid][o] = graph[o][cid] = d
    for a, b, d in links:
        graph[a][b] = graph[b][a] = d
    return graph


class Transit:
    """P(target reaches camera b, dt seconds after leaving a). Starts from map distance,
    then learns real travel times and turn shares from confirmed handoffs."""

    def __init__(self, cams, graph=None, kind="person", miss=0.15, prior_n=4.0):
        self.cams, self.graph, self.kind, self.miss, self.prior_n = list(cams), graph, kind, miss, prior_n
        self.offline = set()
        self.seen = defaultdict(list)   # (a, b) -> learned dts
        self.cache = {}

    def learn(self, a, b, dt):
        self.seen[a, b].append(max(dt, 0.0))
        self.cache.clear()

    def set_offline(self, cams):
        if set(cams) != self.offline:
            self.offline = set(cams)
            self.cache.clear()

    def _reach(self, a):
        """Map prior: {b: (share, metres)}. A neighbour that misses the target, or is offline,
        passes its share on to the cameras behind it."""
        out, frontier, visited = {a: (0.1, 5.0)}, {a: (0.9, 0.0)}, {a}
        for _ in range(4):
            nxt = {}
            for c, (share, dist) in frontier.items():
                ways = {b: d for b, d in self.graph[c].items() if b not in visited}
                for b, d in ways.items():
                    s, m = share / len(ways), dist + d
                    if b not in nxt or s > nxt[b][0]:
                        nxt[b] = (s, m)
            visited |= set(nxt)
            frontier = {}
            for b, (s, m) in nxt.items():
                lost = 1.0 if b in self.offline else self.miss
                if lost < 1:
                    out[b] = (s * (1 - lost), m)
                frontier[b] = (s * lost, m)
        return out

    def edges(self, a):
        """{b: (share, mean log time, spread)}"""
        if a not in self.cache:
            prior = self._reach(a) if self.graph else {b: (1 / len(self.cams), None) for b in self.cams}
            total = self.prior_n + sum(len(self.seen[a, b]) for b in self.cams)
            speed, spread = SPEED[self.kind]
            out = {}
            for b in self.cams:
                share, metres = prior.get(b, (0.0, None))
                logs = [math.log(x + SHIFT) for x in self.seen[a, b]]
                if b in self.offline or not (share or logs):
                    continue
                mu0, sd0 = (math.log(metres / speed + SHIFT), spread) if metres is not None else (math.log(60), 1.5)
                n = self.prior_n + len(logs)
                mu = (self.prior_n * mu0 + sum(logs)) / n
                var = (self.prior_n * (sd0 ** 2 + (mu0 - mu) ** 2) + sum((x - mu) ** 2 for x in logs)) / n
                out[b] = ((self.prior_n * share + len(logs)) / total, mu, max(math.sqrt(var), 0.15))
            self.cache[a] = out
        return self.cache[a]

    def density(self, a, b, dt):
        edge = self.edges(a).get(b)
        if edge is None or dt > HORIZON:
            return 0.0
        share, mu, sd = edge
        x = max(dt, 0.0) + SHIFT
        usual = math.exp(-0.5 * ((math.log(x) - mu) / sd) ** 2) / (x * sd * math.sqrt(2 * math.pi))
        # dt < 0: already at b while still visible at a. Only possible if the views overlap.
        return share * ((1 - SURPRISE) * usual + (SURPRISE / HORIZON if dt >= 0 else 0.0))


@dataclass
class Case:
    id: int
    kind: str                       # person | vehicle
    reason: str
    trail: list                     # [{cam, track, first, last, p, emb, path}], several may be live at once
    status: str = "tracking"        # tracking | lost | closed
    candidates: dict = field(default_factory=dict)  # (cam, track) -> {w, first, last, emb, p}
    rejected: set = field(default_factory=set)
    mark: object = None             # look of the marked track, fixed once that track is SETTLE old

    def __post_init__(self):
        self.mark = self.trail[0]["emb"]

    @property
    def last(self):
        """The most recent sighting; on a tie the one joined last."""
        return max(reversed(self.trail), key=lambda h: h["last"])

    def where(self):
        """Latest known ground position: (t, x, y, sd) or None. Averages cameras that see it now."""
        t = max((max(h["path"]) for h in self.trail if h["path"]), default=None)
        if t is None:
            return None
        now = [h["path"][t] for h in self.trail if t in h["path"]]
        w = np.array([1 / (s * s + 0.05) for _, _, s in now])
        return (t, *(float(v) for v in np.average([p[:2] for p in now], axis=0, weights=w)), float(w.sum() ** -0.5))

    def look(self, emb):
        """Similarity to the ORIGINAL mark and to the latest sighting. Always keeping the original
        in the score stops the case slowly drifting onto someone else. The first sighting's own look
        is no substitute: it keeps changing for as long as that track is in view, whoever it is on."""
        known = [e for e in (self.mark, self.last["emb"]) if e is not None]
        return sum(float(e @ emb) for e in known) / len(known) if known else 0.0


def position_ratio(case, path):
    """How much better "same person" explains the candidate's ground path than "a stranger in the
    crowd" does. None if positions cannot decide."""
    here = case.where()
    if not path or here is None:
        return None
    errs = [(math.hypot(h["path"][t][0] - path[t][0], h["path"][t][1] - path[t][1]),
             0.25 + h["path"][t][2] ** 2 + path[t][2] ** 2)
            for h in case.trail for t in path if t in h["path"]]
    if errs:                              # both cameras see them at the same moments
        d, var = (float(np.median(v)) for v in zip(*errs[-12:]))
    else:
        t1, (x, y, s) = min(path.items())
        t0, x0, y0, s0 = here
        dt = t1 - t0
        if not 0 <= dt <= 30:
            return None
        track = sorted((t, p) for h in case.trail for t, p in h["path"].items() if t0 - 2 <= t <= t0)
        if track[-1][0] - track[0][0] >= 0.8:      # keep going the way they were going, briefly
            (ta, a), (tb, b) = track[0], track[-1]
            go = min(dt, 3) / (tb - ta)
            x0, y0 = x0 + (b[0] - a[0]) * go, y0 + (b[1] - a[1]) * go
        d, var = math.hypot(x - x0, y - y0), 0.25 + s * s + s0 * s0 + (1.2 * dt) ** 2
    return math.exp(-d * d / (2 * var)) / (2 * math.pi * var) / CROWD


class Mesh:
    def __init__(self, transit, calibration, auto=0.9, suggest=0.2, auto_kinds=("person",), site=()):
        """transit: {kind: Transit}. calibration: {kind: (slope, offset)} turning similarity into a
        log likelihood ratio. Kinds outside auto_kinds always wait for a human. site: cameras that
        share one ground tracker, so the same track number there is the same person."""
        self.site = set(site)
        self.transit, self.calibration = transit, calibration
        self.auto, self.suggest, self.auto_kinds = auto, suggest, auto_kinds
        self.cases, self.claimed = {}, set()
        self.events = []        # what happened to cases and why, for the audit log. The engine empties it
        self.arrivals, self.start = defaultdict(dict), None      # arrivals: track -> last seen, past hour

    def open_case(self, cam, track, kind, first, t, emb, reason, path=None):
        """Start following a track. If an open case already owns it, that case is returned."""
        for case in self.cases.values():
            if case.status == "tracking" and any(self._same(h, cam, track) for h in case.trail):
                self._event("open", case, cam, track, human=True, reason=reason, changed=False)
                return case
        case = Case(len(self.cases) + 1, kind, reason, [self._hop(cam, track, first, t, 1.0, emb, path)])
        self.cases[case.id] = case
        self.claimed.add((cam, track))
        self._event("open", case, cam, track, human=True, reason=reason)
        return case

    def _event(self, action, case, cam=None, track=None, human=False, **why):
        self.events.append({"action": action, "by": "operator" if human else "system", "case": case.id,
                            **({} if cam is None else {"cam": cam, "track": track}), **why})

    def _same(self, hop, cam, track):
        """Is this the track of that sighting? Site cameras share track numbers."""
        return hop["track"] == track and (hop["cam"] == cam or {hop["cam"], cam} <= self.site)

    @staticmethod
    def _hop(cam, track, first, last, p, emb, path):
        return {"cam": cam, "track": track, "first": first, "last": last, "p": p, "emb": emb, "path": dict(path or {})}

    def rate(self, cam, kind, t):
        """Strangers arriving per second. A busy camera needs stronger evidence."""
        return (len(self.arrivals[cam, kind]) + 1) / (min(max(t - (self.start or 0), 0), 3600) + 30)

    def observe(self, cam, track, kind, first, t, emb, path=None):
        """One track's current state: its start, latest time, averaged embedding (None if its look could
        not be worked out), and ground path {t: (x, y, sd)} if the camera is calibrated.
        Returns the id of the case this track belongs to, if any."""
        if self.start is None:
            self.start = first
        key, owner = (cam, track), None
        self.arrivals[cam, kind].setdefault(track, t)
        for case in self.cases.values():
            for hop in case.trail if case.status == "tracking" else ():
                if (hop["cam"], hop["track"]) == key:
                    if hop is case.trail[0] and emb is not None and (case.mark is None or t - hop["first"] <= SETTLE):
                        case.mark = emb
                    hop.update(last=t, emb=hop["emb"] if emb is None else emb, path=dict(path or {}))
                    owner = case.id
        if owner or key in self.claimed:
            return owner
        for case in self.cases.values() if cam in self.site else ():
            if case.status == "tracking" and key not in case.rejected and any(
                    self._same(h, cam, track) for h in case.trail):
                case.trail.append(self._hop(cam, track, first, t, 1.0, emb, path))
                case.candidates.pop(key, None)
                self.claimed.add(key)
                self._event("same_track", case, cam, track)
                return case.id
        if emb is None:
            return None
        for case in self.cases.values():
            if case.status != "tracking" or case.kind != kind or key in case.rejected:
                continue
            last = case.last
            # In one camera, two tracks visible at once are two different people.
            if t < last["first"] or any(h["cam"] == cam and first <= h["last"] and t >= h["first"] for h in case.trail):
                case.candidates.pop(key, None)
                continue
            slope, offset = self.calibration[kind]
            llr = slope * case.look(emb) + offset
            fit = position_ratio(case, path)
            if fit is None:
                fit = self.transit[kind].density(last["cam"], cam, first - last["last"]) / self.rate(cam, kind, t)
            w = math.exp(min(max(llr, -30), 30)) * fit
            if w < 1e-4:            # cannot affect any decision; keeps busy scenes cheap
                if case.candidates.pop(key, None):
                    self._rescore(case)
                continue
            case.candidates[key] = {"w": w, "first": first, "last": t, "emb": emb, "path": path, "look": llr, "fit": fit}
            self._rescore(case)
            if kind in self.auto_kinds and case.candidates[key]["p"] >= self.auto:
                self.accept(case.id, cam, track)
                return case.id
        return None

    def _rescore(self, case):
        """Turn weights into shares. Two candidates that look like each other are probably one person
        seen twice (overlapping or successive cameras), so they back each other up, not compete."""
        total = 1.0 + sum(c["w"] for c in case.candidates.values())
        slope, offset = self.calibration[case.kind]
        strong = [(k, c) for k, c in case.candidates.items() if c["w"] > 0.05]
        for (cam, _), c in case.candidates.items():
            support = c["w"]
            for (cam2, _), d in strong if c["w"] > 0.05 else ():
                together = cam == cam2 and c["first"] <= d["last"] and d["first"] <= c["last"]
                if d is not c and not together:
                    llr = slope * float(c["emb"] @ d["emb"]) + offset + SAME_PRIOR
                    support += d["w"] / (1 + math.exp(-llr))
            c["p"] = support / total

    def accept(self, case_id, cam, track, human=False):
        case = self.cases[case_id]
        if case.status != "tracking":
            raise KeyError("case is not open")
        c = case.candidates[cam, track]
        if human:   # only human-checked trips teach the mesh, so mistakes don't reinforce themselves
            self.transit[case.kind].learn(case.last["cam"], cam, c["first"] - case.last["last"])
        came = case.last
        case.trail.append(self._hop(cam, track, c["first"], c["last"], c["p"], c["emb"], c["path"]))
        case.candidates = {}
        self._event("accept", case, cam, track, human, from_cam=came["cam"], from_track=came["track"],
                    p=round(c["p"], 4), look=round(c["look"], 3), fit=round(c["fit"], 6))
        self.claimed.add((cam, track))

    def reject(self, case_id, cam, track):
        """Not our target. If the case already moved there, roll it back to the previous sighting."""
        case, dropped = self.cases[case_id], 0
        if case.status != "tracking":
            self._event("reject", case, cam, track, human=True, changed=False)
            return
        new = (cam, track) not in case.rejected
        for c in self.site | {cam} if cam in self.site else {cam}:     # the same person in every site camera
            case.rejected.add((c, track))
            case.candidates.pop((c, track), None)
        for i, hop in enumerate(case.trail[1:], 1):
            if self._same(hop, cam, track):
                for h in case.trail[i:]:
                    self.claimed.discard((h["cam"], h["track"]))
                dropped = len(case.trail) - i
                case.trail, case.candidates = case.trail[:i], {}
                break
        self._event("reject", case, cam, track, human=True, dropped=dropped, **({} if new or dropped else {"changed": False}))
        self._rescore(case)

    def suggestions(self, case):
        ranked = sorted(case.candidates.items(), key=lambda kv: -kv[1]["w"])
        floor = self.suggest if case.kind in self.auto_kinds else 0.0
        return [(cam, track, c) for (cam, track), c in ranked[:3] if c["p"] >= floor]

    def watching(self, case):
        """Cameras expecting this target, with the time most of the arrivals should fall in."""
        if case.status != "tracking":
            return {}
        t0 = case.last["last"]
        return {b: (t0 + max(math.exp(mu - 2 * sd) - SHIFT, 0), t0 + math.exp(mu + 2 * sd) - SHIFT)
                for b, (share, mu, sd) in self.transit[case.kind].edges(case.last["cam"]).items() if share >= 0.05}

    def close(self, case_id):
        case = self.cases[case_id]
        if case.status == "tracking":
            self._end(case, "closed")
            self._event("close", case, human=True)
        else:       # already over: keep how it ended
            self._event("close", case, human=True, changed=False)

    def _end(self, case, status):
        case.status, case.candidates = status, {}
        self.claimed -= {(h["cam"], h["track"]) for h in case.trail}

    def tick(self, t):
        for case in self.cases.values():
            if case.status == "tracking" and t - case.last["last"] > HORIZON:
                self._end(case, "lost")
                self._event("lost", case, case.last["cam"], case.last["track"], last_seen=round(case.last["last"], 1))
        for seen in self.arrivals.values():
            while seen and t - next(iter(seen.values())) > 3600:
                del seen[next(iter(seen))]
