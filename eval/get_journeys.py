"""Real journeys for eval/next_camera.py: walks, rides and drives with GPS, from Microsoft GeoLife 1.3 (Beijing, 2007 to 2012), and the
streets there from OpenStreetMap (ODbL). GeoLife is for non-commercial research only: never commit it, and look for no person in it.
Only the people who wrote down how they travelled are used, and only in one 7 by 7 km part of the city.
usage: python -I eval/get_journeys.py [geolife.zip roads.json]    makes data/journeys/ (downloads 300 MB unless both files are given)"""
import json, re, shutil, subprocess, sys, zipfile
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
import numpy as np
BOX = 39.96, 116.28, 40.02, 116.36
ZIP = "https://download.microsoft.com/download/F/4/8/F4894AA5-FDBC-481E-9285-D5F8C4C4F039/Geolife%20Trajectories%201.3.zip"
WAYS = "motorway|trunk|primary|secondary|tertiary|unclassified|residential|living_street|service|pedestrian|footway|path|cycleway|steps|motorway_link|trunk_link|primary_link|secondary_link|tertiary_link"
KIND = {"walk": "person", "run": "person", "car": "vehicle", "taxi": "vehicle", "bus": "vehicle", "bike": "bike", "motorcycle": "vehicle"}
out = Path("data/journeys")


def one(job):
    """[(kind, [[seconds, lat, lon], ...])] of one person: pieces in the box, cut where the logger was silent for 15 s."""
    file, user = job
    stamp = lambda a, b: (datetime.strptime(f"{a} {b}", "%Y/%m/%d %H:%M:%S") - datetime(1899, 12, 30)).total_seconds()
    found = []
    with zipfile.ZipFile(file) as z:
        names = [n for n in z.namelist() if f"/Data/{user}/" in n]
        rows = [r.split() for r in z.read(next(n for n in names if n.endswith("labels.txt"))).decode().splitlines()[1:]]
        trips = [(stamp(*r[:2]), stamp(*r[2:4]), KIND[r[4]]) for r in rows if len(r) > 4 and r[4] in KIND]
        for n in names:
            if not n.endswith(".plt"): continue
            v = [r.split(",") for r in z.read(n).decode().splitlines()[6:]]
            p = np.array([[float(r[4]) * 86400, float(r[0]), float(r[1])] for r in v if len(r) == 7])
            if not len(p): continue
            p = p[(p[:, 1] > BOX[0]) & (p[:, 1] < BOX[2]) & (p[:, 2] > BOX[1]) & (p[:, 2] < BOX[3])]
            for a, b, kind in trips:
                q = p[(p[:, 0] >= a) & (p[:, 0] <= b)]
                for piece in np.split(q, np.where(np.diff(q[:, 0]) > 15)[0] + 1):
                    if len(piece) >= 20: found.append((kind, piece))
    return user, found


if __name__ == "__main__":
    out.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) == 3: file, roads = map(Path, sys.argv[1:])
    else:
        file, roads = out / "geolife.zip", out / "osm.json"
        if shutil.disk_usage(out).free < 3e9: sys.exit("less than 3 GB free, stopping")
        subprocess.run(["curl", "-sfL", "--retry", "5", "--max-filesize", "400000000", "-o", file, ZIP], check=True)
        q = f'[out:json][timeout:90];way["highway"~"^({WAYS})$"]({",".join(map(str, BOX))});out geom qt;'
        subprocess.run(["curl", "-sfL", "--retry", "2", "-o", roads, "--data-urlencode", "data=" + q, "https://overpass-api.de/api/interpreter"], check=True)
    size = lambda way: 3 if re.match("motorway|trunk|primary", way) else 2 if re.match("secondary|tertiary", way) else 1 if way in ("unclassified", "residential", "living_street", "service") else 0
    ways = json.loads(roads.read_text(encoding="utf-8"))["elements"]
    lines = [[round(x, 6) for g in e["geometry"] for x in (g["lon"], g["lat"])] for e in ways]
    (out / "roads.json").write_text(json.dumps({"lines": lines, "sizes": [size(e["tags"]["highway"]) for e in ways]}))
    with zipfile.ZipFile(file) as z: users = sorted({m[1] for n in z.namelist() if (m := re.search(r"/Data/(\d+)/labels\.txt$", n))})
    data, meta = [], []
    with ProcessPoolExecutor(6) as pool:
        for user, found in pool.map(one, [(file, u) for u in users]):
            for kind, piece in found: meta.append([user, kind, len(piece)]); data.append(piece)
    np.savez_compressed(out / "journeys.npz", points=np.concatenate(data), meta=np.array(json.dumps(meta)))
    print(len(lines), "streets,", len(users), "people,", {k: sum(m[1] == k for m in meta) for k in sorted({m[1] for m in meta})}, "pieces,", sum(m[2] for m in meta), "points")
