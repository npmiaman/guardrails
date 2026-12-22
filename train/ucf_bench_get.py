"""UCF-Crime step 1: download to data/crime/bench/stream, compressed. All 290 test videos whole (checked against the official
archive's CRC-32), and up to N=20 windows from each of the 1,610 official training videos. Resumable.

Every training video gets the same rule: up to N windows of UNIT frames, each starting at a key frame, evenly spread over the
video. No labels are used to choose them.

usage, from the repo root, in this order (data/crime/ucf_meta/ must hold the official lists, see specs/evaluation.md):
  python train/ucf_bench_get.py index    list the videos: writes index.json and mteb.json to data/crime/bench/
  python train/ucf_bench_get.py test     about 290 whole videos
  python train/ucf_bench_get.py train    windows of the training videos
  python train/ucf_bench_get.py check    optional: a window decodes to the same frames as the whole video, on a few videos
"""
import functools, json, os, sys, zlib
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np, requests
import ucf_bench_fetch as F
from remotezip import open_zip
from ucf_bench_score import D, UNIT, names
N, S, EXTRA = 20, D / "stream", 4      # EXTRA: spare frames for reordering
ARCHIVES = "https://huggingface.co/datasets/jinmang2/ucf_crime/resolve/main/"
ZIPS = ["Anomaly-Videos-Part-1.zip", "Anomaly-Videos-Part-2.zip", "Anomaly-Videos-Part-3.zip", "Anomaly-Videos-Part-4.zip",
        "Testing_Normal_Videos.zip", "Training-Normal-Videos-Part-1.zip", "Training-Normal-Videos-Part-2.zip"]


def save(p, b): t = p.with_name(p.name + ".tmp"); t.write_bytes(b); os.replace(t, p)


def index():
    """index.json: every video in the official archives, with its CRC-32. mteb.json: the single files we download, with sizes."""
    out = {}
    for z in ZIPS:
        for i in open_zip(ARCHIVES + z).infolist():
            n = i.filename.split("/")[-1]
            if n.endswith(".mp4") and "__MACOSX" not in i.filename:
                out.setdefault(n, [z, i.header_offset, i.compress_size, i.file_size, i.compress_type, len(i.filename.encode()), i.CRC])
        print(z, len(out), flush=True)
    save(D / "index.json", json.dumps(out).encode())
    r = requests.get("https://huggingface.co/api/datasets/mteb/ucf-crime?blobs=true", timeout=60); r.raise_for_status()
    save(D / "mteb.json", r.content)
    for s in ("Test", "Train"): print(s, len(names(s)), "listed, not found:", [n for n in names(s) if n not in out])


@functools.cache
def files():
    """video name -> (path on the server, size)"""
    return {x["rfilename"].split("/")[-1]: (x["rfilename"], x["size"]) for x in json.load(open(D / "mteb.json"))["siblings"] if x["rfilename"].endswith(".mp4")}


@functools.cache
def crcs(): return {v: x[6] for v, x in json.load(open(D / "index.json")).items()}


def table(v):
    p = D / "moov" / (v[:-4] + ".z")
    if not p.exists(): save(p, zlib.compress(F.moov(F.Remote(*files()[v]))))
    return F.index(zlib.decompress(p.read_bytes()))


def windows(tab, n):
    """-> [(first frame, last frame + 1)]. A short video is taken whole."""
    _, sizes, keys, _ = tab; T = len(sizes)
    if T <= n * UNIT: return [(0, T)]
    k = np.array([x for x in keys if x + UNIT <= T] or [0]); want = (np.arange(n) + .5) * T / n - UNIT / 2; got = []
    for w in want:
        s = int(k[np.abs(k - w).argmin()])
        if not got or s >= got[-1][0] + UNIT: got.append((s, min(s + UNIT + EXTRA, T)))
    return got


def usable(w):
    a, b = w; n = b - a
    return n - EXTRA if n == UNIT + EXTRA else n


def whole(v, dst=None):
    p = dst or S / v
    if p.exists(): return
    r = F.Remote(*files()[v]); b = r.span(0, r.size)
    if zlib.crc32(b) != crcs()[v]: raise ValueError(f"{v} differs from the official archive")
    save(p, b)


def parts(v):
    """One raw H.264 stream holding the chosen windows back to back, plus their original frame numbers."""
    p, q = S / (v[:-4] + ".h264"), S / (v[:-4] + ".json")
    if p.exists() and q.exists(): return
    tab = table(v); ws = windows(tab, N); r = F.Remote(*files()[v]); off, sizes, _, avcc = tab; samples = []
    for a, b in ws:
        lo, hi = min(off[a:b]), max(o + z for o, z in zip(off[a:b], sizes[a:b])); d = r.span(lo, hi)
        samples += [d[off[i] - lo:off[i] - lo + sizes[i]] for i in range(a, b)]
    save(q, json.dumps({"windows": ws, "frames": len(sizes)}).encode()); save(p, F.annexb(avcc, samples))


def frames(path):
    cap = cv2.VideoCapture(str(path))
    while True:
        ok, f = cap.read()
        if not ok: break
        yield f
    cap.release()


def check():
    tr = names("Train"); few = [v for v in tr if v.startswith("RoadAcc")][:1] + [v for v in tr if v.startswith("Normal") and 5e6 < files()[v][1] < 3e7][:2]
    for v in ["Abuse001_x264.mp4"] + few:
        ws = windows(table(v), N); parts(v); t = D / "check.mp4"; t.unlink(missing_ok=True); whole(v, t)
        want = {i for w in ws for i in range(w[0], w[0] + usable(w))}; full = {i: f for i, f in enumerate(frames(t)) if i in want}; t.unlink()
        got = list(frames(S / (v[:-4] + ".h264"))); pos = same = worst = 0
        for w in ws:
            for k in range(usable(w)):
                if pos + k < len(got) and w[0] + k in full:
                    d = int(np.abs(got[pos + k].astype(int) - full[w[0] + k]).max()); worst = max(worst, d); same += d == 0
            pos += w[1] - w[0]
        print(f"{v}: {len(ws)} windows, {len(got)} of {pos} frames; identical {same}/{len(want)}, worst pixel difference {worst}")


def download(vs, fn, threads):
    bad = []
    def one(v):
        try: fn(v)
        except Exception as e: bad.append((v, repr(e)[:150]))
    with ThreadPoolExecutor(threads) as ex:
        for i, _ in enumerate(ex.map(one, vs), 1):
            if i % 50 == 0: print(i, "of", len(vs), round(F.used[0] / 1e9, 2), "GB", flush=True)
    print("done", len(vs) - len(bad), "failed", bad, round(F.used[0] / 1e9, 2), "GB")
    sys.exit(bool(bad))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("index", "test", "train", "check"): sys.exit(__doc__)
    for d in (S, D / "moov"): d.mkdir(parents=True, exist_ok=True)
    if what == "index": index()
    elif what == "check": check()
    elif what == "test": download(names("Test"), whole, 12)
    else: download(names("Train"), parts, 32)
