"""Fetch real traffic video with track labels into data/traffic, for eval/traffic_tracking.py. About 750 MB of traffic.

- VNTraffic: 17 s of a dense, mixed junction in Hanoi (Zenodo 18195750, CC BY 4.0)
- UA-DETRAC: 8 of the 40 test sequences, chosen at random, at 5 frames/s (abhineet123/ua_detrac, CC BY 4.0). Cars, vans
  and buses in China; the original's "ignore" areas are not in this copy, so correct detections there count as false.
usage: get_traffic.py
"""
import random, struct, subprocess, sys, time, zipfile, zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))
from remotezip import open_zip

OUT = Path("data/traffic")
VN = "https://zenodo.org/api/records/18195750/files/Vehicle_Tracking.zip/content"
UA = "https://huggingface.co/datasets/abhineet123/ua_detrac/resolve/main/ua_detrac_test_set.zip"


def get(url, a, b):
    d = b""
    for _ in range(40):
        d += subprocess.run(["curl", "-sfL", "--connect-timeout", "20", "--speed-limit", "1000", "--speed-time", "30",
                             "-r", f"{a + len(d)}-{b}", url], capture_output=True).stdout
        if len(d) == b - a + 1: return d
        time.sleep(1)
    raise RuntimeError("download failed")


def main():
    vn, z = OUT / "vn", OUT / "vn" / "Vehicle_Tracking.zip"; vn.mkdir(parents=True, exist_ok=True)
    if not z.exists(): subprocess.run(["curl", "-sfL", "--retry", "3", "-o", str(z), VN], check=True)
    with zipfile.ZipFile(z) as f:
        for n in ("VNTraffic_GroundTruth.txt", "VNTraffic_Original-video.mp4"): (vn / n).write_bytes(f.read("VNTraffic/" + n))
    rz = open_zip(UA); order = sorted(rz.infolist(), key=lambda i: i.header_offset); by = defaultdict(list)
    after = {a.filename: b.header_offset for a, b in zip(order, order[1:])}
    for i in order:
        if not i.is_dir(): by[i.filename.split("/")[0]].append(i)
    pick = random.Random(7).sample(sorted(k for k in by if k.startswith("detrac_")), 8)

    def sequence(n):
        ms = by[n]; a, b = ms[0].header_offset, after.get(ms[-1].filename, rz.start_dir) - 1
        assert b - a < 400e6, "members of a sequence are not next to each other"
        d, o = get(UA, a, b), OUT / "detrac" / n; o.mkdir(parents=True, exist_ok=True); k = 0
        for i in ms:
            name = i.filename.split("/")[-1]
            if name.endswith(".jpg") and (int(name[3:8]) - 1) % 5 or name.endswith(".zip"): continue     # 25 -> 5 frames/s
            assert name.replace(".", "").isalnum()
            p = i.header_offset - a; nl, el = struct.unpack("<HH", d[p+26:p+30]); r = d[p+30+nl+el:p+30+nl+el+i.compress_size]
            r = zlib.decompress(r, -15) if i.compress_type == 8 else r
            assert zlib.crc32(r) == i.CRC; (o / name).write_bytes(r); k += 1
        return n, k
    with ThreadPoolExecutor(3) as ex:
        for r in ex.map(sequence, pick): print(*r, flush=True)
    (OUT / "detrac" / "split.txt").write_text("\n".join(["tune " + p for p in pick[:4]] + ["heldout " + p for p in pick[4:]]))


if __name__ == "__main__":
    main()
