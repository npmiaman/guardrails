"""Embed a CARLA ReID subset with the production vehicle embedder and cache to data/vehicles/features.npz

Data: sekilab/VehicleReIdentificationDataset (CARLA simulator, Apache-2.0 repo licence), a 2.5 GB zip on Dropbox.
Only two byte ranges of the zip are fetched (<=1.2 GB): the 50 gallery/query vehicles and the last ~1 GB of
train (all 600 train vehicles, >=25 views each). Zip members are stored uncompressed, so no unzip, no archive
code ever runs; images are decoded by OpenCV only. Run: .venv/bin/python -I eval/vehicle_features.py
Writes features.npz: f (N,512), vid, cam, split(0 train,1 gallery,2 query), h, w, rgb (mean colour of crop centre).
"""
import pickle, re, struct, subprocess, sys, time
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
D = ROOT / "data" / "vehicles"; RAW = D / "raw"; RAW.mkdir(parents=True, exist_ok=True)
URL = "https://www.dropbox.com/scl/fi/yfqjsd15k91ln71l26gik/VeRi_CARLA_dataset.zip?rlkey=uu83upmspkfkrabsyaob370lo&dl=1"
SIZE = 2529020889; TRAIN_BYTES = 1_000_000_000

def curl(a, b, out):
    part = out.with_name(out.name + ".part")     # so an interrupted download never looks finished
    subprocess.run(["curl", "-sfL", "--retry", "3", "-r", f"{a}-{b}", "-o", str(part), URL], check=True)
    part.replace(out)

def directory():
    p = RAW / "cd.bin"
    if not p.exists():
        tail = RAW / "tail.bin"; curl(SIZE - 3_000_000, SIZE - 1, tail); t = tail.read_bytes()
        i = t.rfind(b"PK\x05\x06"); n, size, off = struct.unpack("<HII", t[i + 10:i + 20])
        curl(off, off + size - 1, p)
    cd, p, ents = p.read_bytes(), 0, []
    while cd[p:p + 4] == b"PK\x01\x02":
        meth = struct.unpack("<H", cd[p + 10:p + 12])[0]; cs, us, nl, el, cl = struct.unpack("<IIHHH", cd[p + 20:p + 34])
        off = struct.unpack("<I", cd[p + 42:p + 46])[0]; name = cd[p + 46:p + 46 + nl].decode()
        if name.endswith(".jpg"): ents.append((name, meth, cs, off))
        p += 46 + nl + el + cl
    return sorted(ents, key=lambda e: e[3])

def main():
    ents = directory(); assert all(e[1] == 0 for e in ents)          # stored, not compressed
    gq = [e for e in ents if not e[0].startswith("image_train")]
    start = ents[-1][3] - TRAIN_BYTES
    parts = [("gq", 0, max(e[3] + 30 + 300 + e[2] for e in gq)), ("train", start, SIZE - 3_000_000 - 1)]
    for name, a, b in parts:
        f = RAW / f"{name}.bin"
        if not f.exists() or f.stat().st_size < b - a + 1: curl(a, b, f); print("fetched", name, f.stat().st_size, flush=True)
    from guardrails.vision import Embedder
    emb = Embedder(); emb.vehicles([np.zeros((64, 64, 3), np.uint8)])  # load model
    keep = [e for e in ents if e in gq or e[3] >= start]
    blobs = {"gq": (RAW / "gq.bin").read_bytes(), "train": (RAW / "train.bin").read_bytes()}
    rows, t0, tm = [], time.time(), 0.0
    for i in range(0, len(keep), 64):
        crops, meta = [], []
        for name, _, cs, off in keep[i:i + 64]:
            b, base = (blobs["train"], start) if not name.startswith(("image_gallery", "image_query")) else (blobs["gq"], 0)
            o = off - base; nl, el = struct.unpack("<HH", b[o + 26:o + 30]); d = b[o + 30 + nl + el:o + 30 + nl + el + cs]
            im = cv2.imdecode(np.frombuffer(d, np.uint8), cv2.IMREAD_COLOR)
            m = re.search(r"_(\d+)_(\d+)\.jpg$", name); sp = 0 if name.startswith("image_train") else 1 if "gallery" in name else 2
            h, w = im.shape[:2]; c = im[h // 3:2 * h // 3, w // 3:2 * w // 3].reshape(-1, 3).mean(0)[::-1]
            crops.append(im); meta.append((int(m[2]), int(m[1]), sp, h, w, *c))
        s = time.time(); f = emb.vehicles(crops); tm += time.time() - s
        rows += [(np.asarray(v), *m) for v, m in zip(f, meta)]
        if i % 1280 == 0: print(i, len(keep), f"{time.time()-t0:.0f}s", flush=True)
    M = np.array([r[1:] for r in rows], np.float32)
    np.savez(D / "features.npz", f=np.stack([r[0] for r in rows]).astype(np.float32), vid=M[:, 0].astype(int), cam=M[:, 1].astype(int),
             split=M[:, 2].astype(int), h=M[:, 3].astype(int), w=M[:, 4].astype(int), rgb=M[:, 5:8], ms_per_crop=np.array(1000 * tm / len(rows)))
    print("done", len(rows), f"{1000*tm/len(rows):.1f} ms/crop embed only", flush=True)
if __name__ == "__main__": main()
