"""Fetch 30 s from 4 WILDTRACK cameras (about 600 MB of a 6.8 GB archive) and build videos + labels.
usage: get_wildtrack.py [heldout]   heldout = the next 30 s. Has influenced a design choice, so no longer unseen"""
import json, struct, subprocess, sys, time, zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np
URL, SIZE = "https://huggingface.co/datasets/sein123/wildtrack/resolve/main/Wildtrack_dataset_full.zip", 6807496358
CAMS, FRAMES, out = ["C1", "C3", "C4", "C6"], range(0, 300, 5), Path("data/wildtrack")
videos = Path("demo")
if "heldout" in sys.argv:
    FRAMES = range(300, 600, 5); out = videos = out / "heldout"
out.mkdir(parents=True, exist_ok=True)         # cv2.imwrite fails silently without it
def get(a, b):
    d = b""
    for _ in range(40):                        # a stalled or dropped download carries on from where it stopped
        d += subprocess.run(["curl", "-sfL", "--connect-timeout", "20", "--speed-limit", "1000", "--speed-time", "30",
                             "-r", f"{a + len(d)}-{b}", URL], capture_output=True).stdout
        if len(d) == b - a + 1: return d
        time.sleep(2)
    raise RuntimeError(f"download failed at bytes {a}-{b}")
b, files, i, prev, wrap = get(SIZE - 2_000_000, SIZE - 1), {}, 0, 0, 0
while (i := b.find(b"PK\x01\x02", i)) >= 0:
    h = struct.unpack("<4s6H3I5H2I", b[i:i+46])
    if h[16] < prev: wrap += 1 << 32          # archive is over 4 GB but stores 32-bit offsets
    prev = h[16]
    files[b[i+46:i+46+h[10]].decode("utf8", "replace")] = (h[16] + wrap, h[8], h[4]); i += 46
def read(name):
    off, size, method = files[name]
    d = get(off, off + size + 400); s = 30 + sum(struct.unpack("<2H", d[26:30]))
    return zlib.decompress(d[s:s+size], -15) if method == 8 else d[s:s+size]
def frame(job):
    c, f = job; p = out / f"{c}_{f:08d}.jpg"
    if not p.exists():
        im = cv2.imdecode(np.frombuffer(read(f"Wildtrack_dataset/Image_subsets/{c}/{f:08d}.png"), np.uint8), 1)
        cv2.imwrite(str(p), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
def label(f): return json.loads(read(f"Wildtrack_dataset/annotations_positions/{f:08d}.json"))
with ThreadPoolExecutor(12) as ex:
    list(ex.map(frame, [(c, f) for c in CAMS for f in FRAMES]))
    labels = list(ex.map(label, FRAMES))
json.dump([{c: {p["personID"]: [v[k] for k in ("xmin", "ymin", "xmax", "ymax")] for p in fr for v in p["views"]
                if v["viewNum"] == int(c[1]) - 1 and v["xmin"] >= 0} for c in CAMS} for fr in labels], open(out / "labels.json", "w"))
for c in CAMS:                                 # frames go in by pipe: ffmpeg on Windows has no glob input
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-c:v", "mjpeg", "-framerate", "2", "-i", "-",
                    "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", f"{videos}/{c}.mp4"],
                   input=b"".join(p.read_bytes() for p in sorted(out.glob(f"{c}_*.jpg"))), check=True)
json.dump([{str(p["personID"]): (-3 + .025 * (p["positionID"] % 480), -9 + .025 * (p["positionID"] // 480)) for p in fr}
           for fr in labels], open(out / "positions.json", "w"))
if videos != Path("demo"):
    (out / "cameras.json").write_text(Path("demo/cameras.json").read_text())
