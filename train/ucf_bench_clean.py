"""UCF-Crime, optional: free disk space. Deletes downloaded streams whose features are saved and check out. Only touches
data/crime/bench/stream.
usage: python train/ucf_bench_clean.py"""
import json, shutil
import numpy as np
from ucf_bench_get import S, usable
from ucf_bench_score import D, UNIT, names
free, left, bad = 0, 0, []
for part in ("Test", "Train"):
    for v in names(part):
        p = S / (v if part == "Test" else v[:-4] + ".h264"); f = D / "feats" / (v[:-4] + ".npz")
        if not p.exists(): continue
        w = None if part == "Test" else json.loads(p.with_suffix(".json").read_text())["windows"]
        if not f.exists(): left += sum(-(-usable(x) // UNIT) for x in w) if w else 0; continue
        with np.load(f) as z:
            n = len(z["start"]); want = -(-int(z["frames"]) // UNIT) if w is None else sum(-(-usable(x) // UNIT) for x in w)
            ok = n == want and z["dino"].shape == (n, 768) and z["clip"].shape == (n, 512) and z["motion"].shape == (n, 16) and all(np.isfinite(z[k]).all() for k in ("dino", "clip", "motion"))
        if ok: free += p.stat().st_size; p.unlink()
        else: bad.append(v)
print(f"freed {free / 1e9:.2f} GB; features that failed the check: {bad}; units still to extract: {left}; disk free {shutil.disk_usage('.').free / 1e9:.1f} GB")
