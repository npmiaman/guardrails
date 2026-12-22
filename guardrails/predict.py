"""Where may somebody show up again after leaving the cameras' view? Streets, speed and direction in, next cameras out.

From the last camera every street is followed outwards by the shortest way. Each spot that can be reached is one possible
destination, so one route. The first camera on a route is where that person would be seen next. As time passes, routes that
should have shown them by now lose weight, and what is left are the slow, the hidden and the ones who went another way.
Nothing here is random, and nothing is decided: it only says where to look. See specs/predict.md.
"""
import heapq
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

TOLD = 30.0         # m along a route before its direction counts as the direction somebody took
CELL = 1e-4         # degrees, about 11 m
JOIN = 9.0          # m, street points this close are one
BREAK = 30.0        # m, a street that ends this close to another is joined to it: the map leaves small breaks
SLOWER = 9.0, 1.8, 1.3, 1.0      # how much longer a metre takes a driver, by street size
BUSY = 0.0, 0.3, 1.0, 3.0         # and how much of the traffic a metre of it has
STOPPED = 0.1       # share of people who stop or go indoors on the way, so no camera will show them


def metres(a, b):
    """Between two (lat, lon), good to a fraction of a percent over a few km."""
    k = math.pi / 180 * 6_371_000
    return math.hypot((a[0] - b[0]) * k, (a[1] - b[1]) * k * math.cos(math.radians((a[0] + b[0]) / 2)))


def bearing(a, b):
    """Compass direction from a to b, degrees."""
    return math.degrees(math.atan2((b[1] - a[1]) * math.cos(math.radians(a[0])), b[0] - a[0])) % 360


class Roads:
    """Streets as a graph. lines: one list per street, [lon, lat, lon, lat, ...]. sizes, if known, one per street:
    0 only on foot, 1 small, 2 middle, 3 main road."""

    def __init__(self, lines, sizes=None, step=40.0):
        self.size, self.memo = [], {}
        self.at, self.links, self.cells, self.known = [], [], defaultdict(list), {}
        for flat, size in zip(lines, sizes or [1] * len(lines)):
            last = None
            for i in range(0, len(flat) - 1, 2):
                here = (flat[i + 1], flat[i])
                if last is not None:        # long straight pieces get points in between, so a camera is never far from one
                    a, n = self.at[last], int(metres(self.at[last], here) // step)
                    for j in range(1, n + 1):
                        f = j / (n + 1)
                        last = self._link(last, self._node(size, (a[0] + (here[0] - a[0]) * f, a[1] + (here[1] - a[1]) * f)), size)
                node = self._node(size, here)
                last = node if last is None else self._link(last, node, size)
        for n in [n for n, near in enumerate(self.links) if len(near) == 1]:
            known = self.links[n].keys() | {n} | {m for k in self.links[n] for m in self.links[k]}
            near = min(((metres(self.at[n], self.at[m]), m) for m in self._around(self.at[n], 4) if m not in known), default=(BREAK, None))
            if near[0] < BREAK:
                self._link(n, near[1], self.size[n])
        # the largest connected part: somebody cannot get onto a street that joins nothing
        seen, best = [False] * len(self.at), []
        for i in range(len(self.at)):
            if not seen[i]:
                seen[i], part = True, [i]
                for n in part:
                    for m in self.links[n]:
                        if not seen[m]:
                            seen[m] = True
                            part.append(m)
                best = max(best, part, key=len)
        self.main = set(best)

    def _around(self, p, reach):
        x, y = round(p[1] / CELL), round(p[0] / CELL)
        for i in range(-reach, reach + 1):
            for j in range(-reach, reach + 1):
                yield from self.cells.get((x + i, y + j), ())

    def _node(self, size, p):
        near = min(((metres(p, self.at[n]), n) for n in self._around(p, 1)), default=(JOIN, None))
        if near[0] < JOIN:
            self.size[near[1]] = max(self.size[near[1]], size)
            return near[1]
        self.at.append(p)
        self.size.append(size)
        self.links.append({})
        self.cells[round(p[1] / CELL), round(p[0] / CELL)].append(len(self.at) - 1)
        return len(self.at) - 1

    def _link(self, a, b, size):
        if a != b:
            size = max(size, self.links[a].get(b, (0, 0))[1])
            self.links[a][b] = self.links[b][a] = metres(self.at[a], self.at[b]), size
        return b

    def nearest(self, p, within=60.0):
        """The street point at a camera, or None if the map has no street there."""
        if (p, within) not in self.known:       # cameras do not move
            near = min(((metres(p, self.at[n]), n) for n in self._around(p, int(within / 8)) if n in self.main), default=(within, None))
            self.known[p, within] = near[1] if near[0] < within else None
        return self.known[p, within]

    def ways(self, start, reach, driving=False):
        """Quickest ways from `start`: [(node, the node before, metres)], quickest first. Drivers stay off footpaths and
        rather go round by a main road than through small ones."""
        key = start, driving
        if key in self.memo and self.memo[key][0] >= reach:
            return [w for w in self.memo[key][1] if w[2] <= reach]
        done, queue, out = set(), [(0.0, 0.0, start, None)], []
        while queue:
            cost, d, n, before = heapq.heappop(queue)
            if n in done:
                continue
            done.add(n)
            out.append((n, before, d))
            for m, (step, size) in self.links[n].items():
                if m not in done and d + step <= reach and not (driving and size == 0):
                    heapq.heappush(queue, (cost + step * (SLOWER[size] if driving else 1), d + step, m, n))
        if len(self.memo) > 500:
            self.memo.clear()
        self.memo[key] = reach, out
        return out


def later(d, waited, speed, spread):
    """Chance that somebody who covers d metres at an unknown speed has not got there yet after `waited` seconds."""
    if waited <= 0:
        return 1.0
    if d <= 0:
        return 0.0
    return 0.5 * math.erfc((math.log(waited) - math.log(d / speed)) / spread / math.sqrt(2))


def predict(roads, cameras, last, waited, speed, spread, heading=None, trust=2.0, miss=0.15, offline=(), usual=600.0, back=0.1, driving=False, area=True, wider=1.0):
    """cameras: {name: (lat, lon)}. last: the camera, or the (lat, lon), of the last sighting, `waited` seconds ago.
    speed, spread: usual metres a second and spread of its logarithm. heading: compass degrees they left in, if known, and
    `trust` how much to believe it. usual: metres a trip typically goes on for. back: share who turn round. wider: how many
    times further to look than usual, where cameras are few.
    -> {"cameras": [{id, p, metres, from, to}], "gone": p, "area": [(lat, lon, weight)]}, times in seconds after the sighting.
    p: the chance that this is the next camera to show them. gone: that none will."""
    place = {c: n for c, p in cameras.items() if c not in offline and (n := roads.nearest(p)) is not None}
    start = place.get(last) if last in cameras else roads.nearest(last)
    if last in cameras and start is None:
        start = roads.nearest(cameras[last])
    if start is None:
        return None
    here = defaultdict(list)
    for c, n in place.items():
        here[n].append(c)
    far = speed * math.exp(1.5 * spread) * max(waited, 0)
    ways = roads.ways(start, max(3 * usual * wider, min(far, 5 * usual)), driving)
    # how likely each spot is the destination: trips of every length up to `usual` and then fewer, shared among the
    # metres of street that far away, so a dense quarter does not pull everybody in
    ring, bearings, dist, long = defaultdict(float), {}, {}, {}
    for n, b, d in ways:
        dist[n], long[n] = d, d - dist[b] if b is not None else 0.0
        ring[int(d // 100)] += long[n]
        bearings[n] = bearings[b] if b is not None and dist[b] >= TOLD else bearing(roads.at[start], roads.at[n]) if b is not None else None
    weight = {n: math.exp(-d / usual) * long[n] / ring[int(d // 100)] * (BUSY[roads.size[n]] if driving else 1) for n, _, d in ways if d > 0}
    if heading is not None:
        for n in weight:
            weight[n] *= math.exp(trust * (math.cos(math.radians(bearings[n] - heading)) - 1))
    total = sum(weight.values())
    if not total:
        return None
    # beyond[n]: weight of all destinations whose way leads through n
    beyond = defaultdict(float)
    for n, b, _ in reversed(ways):
        beyond[n] += weight.get(n, 0) / total
        if b is not None:
            beyond[b] += beyond[n]
    passed, got = {}, defaultdict(float)       # passed: share that slipped by every camera up to here
    for n, b, d in ways:
        slip = passed[b] if b is not None else 1.0
        wait = later(d, waited, speed, spread)
        for c in here.get(n, ()):
            if c == last or d == 0:
                continue
            got[c] += beyond[n] * slip * (1 - miss) * wait
            slip *= miss
        passed[n] = slip
    moving = 1 - STOPPED - back
    scores = {c: moving * v for c, v in got.items()}
    if last in place:
        turn = usual / 6
        scores[last] = back * (1 - miss) * later(2 * turn, waited, speed, 1.0)
    none = STOPPED + back * miss + moving * sum(weight[n] / total * passed[n] for n in weight)
    everything = sum(scores.values()) + none
    out = []
    for c, v in scores.items():
        d, s = (dist[place[c]], spread) if c != last else (2 * usual / 6, 1.0)
        out.append({"id": c, "p": v / everything, "metres": round(d), "from": d / speed * math.exp(-1.645 * s), "to": d / speed * math.exp(1.645 * s)})
    out.sort(key=lambda c: -c["p"])
    if not area:
        return {"cameras": out, "gone": none / everything}
    # where they are now if still moving: every street point on a way, by how well its distance fits the time that has passed
    fits = lambda d: math.exp(-0.5 * (math.log(max(d, 10.0) / (speed * max(waited, 5.0))) / spread) ** 2) / max(d, 10.0)
    area = [(*roads.at[n], beyond[n] * passed[n] * fits(d)) for n, _, d in ways if d > 0]
    whole = sum(a[2] for a in area) or 1.0
    return {"cameras": out, "gone": none / everything, "area": sorted(((y, x, w / whole) for y, x, w in area), key=lambda a: -a[2])}


# How people get about: usual metres a second, spread of its logarithm, how far a trip goes on, share who turn round,
# and whether they are bound to streets for cars. Chosen on half of the people in eval/next_camera.py.
MODES = {"walk": (1.4, 0.45, 400.0, 0.1, False), "bicycle": (4.0, 0.45, 800.0, 0.1, False), "vehicle": (8.0, 0.8, 1000.0, 0.03, True)}
BLEND = 0.5         # weight of a measured speed against the usual one
MAP = 2.0           # the map counts as much as this many confirmed trips
WEIGHTS = Path(__file__).with_name("next_camera.json")         # made by eval/train_next.py


class Past:
    """Where others went from each camera. A map does not know which way people usually go; confirmed trips do.
    Only teach it trips a human confirmed, so that mistakes do not reinforce themselves. It holds no identities."""

    def __init__(self, trips=()):
        self.trips, self.into = defaultdict(list), defaultdict(list)    # (mode, camera) -> [(next camera, seconds, heading, camera before)], and [where from]
        for t in trips:
            self.learn(*t)

    def learn(self, mode, a, b, seconds, heading=None, before=None):
        self.trips[mode, a].append((b, max(float(seconds), 1.0), heading, before))
        self.into[mode, b].append(a)


SPARSE = 60, 2200.0, 2.0     # where the 60th nearest camera is further than this many metres, the next one may be further too:
                              # look up to twice as far. 2200 m is about where it is for 1 camera in 10 at 10 cameras per km2


def sparse(cameras, last):
    """How many times further than usual to look from `last`, because the cameras around it are few."""
    k, far, most = SPARSE
    if last not in cameras or len(cameras) <= k:
        return 1.0
    at = cameras[last]
    d = sorted(metres(at, p) for p in cameras.values())[k]
    return min(max((d / far) ** 2, 1.0), most)


def signals(roads, cameras, last, before, mode, heading, past, offline=()):
    """What is known about every camera that could be next, one row each: (cameras, rows, metres there, share who are seen again)."""
    _, _, usual, back, driving = MODES[mode]
    ask = lambda heading: predict(roads, cameras, last, 0, 1.0, .5, heading, offline=offline, usual=usual, back=back, driving=driving, area=False, wider=sparse(cameras, last))
    r = ask(heading)
    if r is None:
        return None
    share = lambda r: {c["id"]: c["p"] / max(1 - r["gone"], 1e-9) for c in r["cameras"]}
    there, told, blind = {c["id"]: c["metres"] for c in r["cameras"]}, share(r), share(r if heading is None else ask(None))
    trips, on = past.trips.get((mode, last), ()), lambda c: c in cameras and c not in offline
    alike = [heading is None or h is None or math.cos(math.radians(h - heading)) > 0.5 for _, _, h, _ in trips]
    every, same = Counter(t[0] for t in trips), Counter(t[0] for t, ok in zip(trips, alike) if ok)
    prev, new = Counter(t[0] for t in trips if before and t[3] == before), Counter(t[0] for t in trips[-5:])
    ways, two = Counter(past.into.get((mode, last), ())), Counter()
    for b, n in every.items():          # and where they went after that
        for t in past.trips.get((mode, b), ())[-60:]:
            two[t[0]] += n / len(trips) / 60
    at = cameras[last]
    crow = {c: metres(at, p) for c, p in cameras.items()}
    close = sorted(crow, key=crow.get)
    place, rank = {c: i for i, c in enumerate(close)}, {c: i for i, c in enumerate(sorted(told, key=told.get, reverse=True))}
    ids = sorted(c for c in {*told, *every, *ways, *close[:12], last} if on(c))
    rows = []
    for c in ids:
        node = roads.nearest(cameras[c])
        size = roads.size[node] if node is not None else -1
        rows.append((math.log((MAP * told.get(c, 0) + same[c]) / (MAP + sum(same.values())) + 1e-3), math.log((MAP * told.get(c, 0) + every[c]) / (MAP + len(trips)) + 1e-3),
                     math.log(told.get(c, 0) + 1e-5), math.log(blind.get(c, 0) + 1e-5), math.log(prev[c] + .1), math.log(new[c] + .1), math.log(ways[c] + .1),
                     math.log1p(min(len(past.into.get((mode, c), ())), 80)), math.log(min(there.get(c, 9999), 6000) + 50), math.log(crow[c] + 50), math.log1p(min(place[c], 60)), math.log1p(min(rank.get(c, 60), 60)),
                     math.cos(math.radians(bearing(at, cameras[c]) - heading)) if heading is not None and c != last else 0, c == last, c == before, math.log(two[c] + .01), size == 3, size <= 0, c not in there, not every[c]))
    return ids, np.array(rows, float).reshape(len(ids), -1), {c: there.get(c, round(1.3 * crow[c])) for c in ids}, 1 - r["gone"]


def _weights(memo={}):
    if not memo:
        memo.update(json.loads(WEIGHTS.read_text(encoding="utf-8")))
    return memo


def ranked(rows, w):
    """Signals -> chances that add up to one."""
    v = (rows - w["mean"]) / w["spread"] @ np.array(w["weights"])
    v = np.exp(v - v.max())
    return v / v.sum()


def between(roads, a, b, driving=False, reach=6000.0):
    """The way from one place to another: (metres, [(lat, lon), ...]), or None if there is none that short."""
    start, end = roads.nearest(a), roads.nearest(b)
    if start is None or end is None:
        return None
    before = {n: (m, d) for n, m, d in roads.ways(start, reach, driving)}
    if end not in before:
        return None
    path, n = [], end
    while n is not None:
        path.append(roads.at[n])
        n = before[n][0]
    return before[end][1], path[::-1]


def expect(roads, cameras, seen, waited, mode="walk", heading=None, offline=(), miss=0.15, past=None, area=True):
    """The same question again after every sighting. seen: [(camera, seconds), ...], oldest first; `waited` s since the last.
    From two sightings it works out the average speed and the direction they arrived in. A speed that no way explains
    (too fast for this mode) is not used. heading: compass degrees, if somebody saw which way they went. past: a Past, if any.
    The cameras come in the order learned in eval/train_next.py. Watch the first `watch` of them."""
    speed, spread, usual, back, driving = MODES[mode]
    trail, measured = [], None
    for (a, t0), (b, t1) in zip(seen, seen[1:]):
        way = between(roads, cameras[a], cameras[b], driving) if a != b else None
        trail.append(way[1] if way else [cameras[a], cameras[b]])
        measured = way[0] / (t1 - t0) if way and t1 > t0 and way[0] > 50 else None
    fits = measured is not None and abs(math.log(measured / speed)) < 3 * spread
    if trail and heading is None and len(trail[-1]) > 1:
        path = trail[-1]                # the direction of the last stretch
        i = next((i for i in range(len(path) - 2, -1, -1) if metres(path[i], path[-1]) >= TOLD), 0)
        heading = bearing(path[i], path[-1]) if metres(path[i], path[-1]) > 5 else None
    if fits:                            # they may have waited somewhere on the way, so this only moves the usual speed
        speed = math.exp((1 - BLEND) * math.log(speed) + BLEND * math.log(measured))
    last, before = seen[-1][0], next((c for c, _ in reversed(seen[:-1]) if c != seen[-1][0]), None)
    known = signals(roads, cameras, last, before, mode, heading, past or Past(), offline)
    if known is None:
        return None
    ids, rows, far, again = known
    took = defaultdict(list)
    for b, seconds, _, _ in (past or Past()).trips.get((mode, last), ()):
        took[b].append(seconds)
    out = []
    for c, share in zip(ids, ranked(rows, _weights()["modes"][mode]) if ids else ()):
        d, s = (2 * usual / 6, 1.0) if c == last else (far[c], spread)
        if len(took[c]) >= 3 and c != last:     # how long others took says more than the map
            d = speed * float(np.median(took[c]))
        out.append({"id": c, "p": again * float(share) * later(d, waited, speed, s), "metres": round(far[c]), "from": d / speed * math.exp(-1.645 * s), "to": d / speed * math.exp(1.645 * s)})
    everything = sum(c["p"] for c in out) + 1 - again
    for c in out:
        c["p"] /= everything
    out.sort(key=lambda c: -c["p"])
    gone = (1 - again) / everything
    # how many cameras have to be watched to hold the right one 9 times in 10, if they show up again at all
    enough = _weights()["modes"][mode]["enough" if past and past.trips.get((mode, last)) else "enough_without_trips"]
    reach, watch = 0.0, 0
    while watch < len(out) and reach < enough * (1 - gone):
        reach, watch = reach + out[watch]["p"], watch + 1
    r = {"cameras": out, "gone": gone, "watch": watch, "learned": len(past.trips.get((mode, last), ())) if past else 0}
    if area:
        r["area"] = predict(roads, cameras, last, waited, speed, spread, heading, miss=miss, offline=offline, usual=usual, back=back, driving=driving)["area"]
    return {**r, "trail": trail, "measured": measured, "believed": fits, "speed": speed, "heading": heading}
