"""UCF-Crime step 2: streams in data/crime/bench/stream -> one feature row per unit of 32 consecutive original frames.

Training windows and test videos go through the same code: frames 8 and 24 of each unit, squashed to 224x224, through
DINOv2-small (CLS + mean patch, 768) and CLIP ViT-B/16 (image embedding, 512), averaged; plus a 4x4 motion grid (16).
Resumable per video. Needs an NVIDIA GPU, `transformers`, and both models in weights/ (see specs/evaluation.md).
usage: python train/ucf_bench_extract.py"""
import json, os, queue, threading, time
import cv2, numpy as np, torch
from ucf_bench_get import S, frames, usable
from ucf_bench_score import D, UNIT, names
OUT, PICK, BATCH, READERS = D / "feats", (8, 24), 64, 3
cv2.setNumThreads(2); torch.set_num_threads(2)


def units(path, spans):
    """Yield (two 224x224 RGB frames, motion grid) per unit. spans: (frames in stream, frames to use) per window, or None."""
    it = frames(path); n = 0
    def pack(buf, small):
        a = [cv2.cvtColor(cv2.resize(buf[min(p, len(buf) - 1)], (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB) for p in PICK]
        g = np.stack(small).astype(np.float32); d = np.abs(g[1:] - g[:-1]).mean(0) if len(g) > 1 else np.zeros((64, 64), np.float32)
        return np.stack(a), d.reshape(4, 16, 4, 16).mean((1, 3)).ravel() / 32
    def cut(src, use, total):
        nonlocal n
        buf, small = [], []
        for i, f in enumerate(src):
            n += 1
            if i < use:
                buf.append(f)
                if i % 4 == 0: small.append(cv2.cvtColor(cv2.resize(f, (64, 64), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))
                if len(buf) == UNIT: yield pack(buf, small); buf, small = [], []
            if total and i + 1 == total: break
        if buf: yield pack(buf, small)
    if spans is None: yield from cut(it, 1 << 60, 0)
    else:
        for total, use in spans: yield from cut(it, use, total)
    yield n


def main():
    from transformers import AutoModel, CLIPVisionModelWithProjection
    OUT.mkdir(exist_ok=True)
    MD, SD = (torch.tensor(x).view(1, 3, 1, 1).cuda().half() for x in ((.485, .456, .406), (.229, .224, .225)))
    MC, SC = (torch.tensor(x).view(1, 3, 1, 1).cuda().half() for x in ((.48145466, .4578275, .40821073), (.26862954, .26130258, .27577711)))
    dino = AutoModel.from_pretrained("weights/crime_dinov2_small", dtype=torch.float16).cuda().eval()
    clip = CLIPVisionModelWithProjection.from_pretrained("weights/crime_clip_b16", dtype=torch.float16).cuda().eval()
    test = names("Test"); tr = names("Train"); a = [v for v in tr if "Normal" not in v]; b = [v for v in tr if "Normal" in v]
    rng = np.random.default_rng(0); rng.shuffle(a); rng.shuffle(b)
    order = [(v, 1) for v in test] + [(v, 0) for p in zip(a, b) for v in p] + [(v, 0) for v in a[len(b):] + b[len(a):]]
    todo = [(v, t) for v, t in order if not (OUT / (v[:-4] + ".npz")).exists()]; print(len(todo), "videos to do", flush=True)
    part = {}; q = queue.Queue(maxsize=6); jobs = iter(todo); jl = threading.Lock()
    def reader():
        while True:
            with jl: j = next(jobs, None)
            if j is None: break
            v, t = j; p = S / (v if t else v[:-4] + ".h264")
            if not p.exists(): print("SKIPPED, not downloaded:", v, flush=True); continue
            try:
                w = None if t else json.loads(p.with_suffix(".json").read_text())["windows"]
                r, k = [], 0                                   # long videos go to the GPU in pieces, to keep RAM low
                for x in units(p, None if t else [(b - a, usable((a, b))) for a, b in w]):
                    if isinstance(x, int): n = x; break
                    r.append(x); k += 1
                    if len(r) == 128: q.put((v, None, None, np.stack([x[0] for x in r]), np.stack([x[1] for x in r]))); r = []
                if w: assert n == sum(b - a for a, b in w), f"decoded {n} frames"
                starts = np.arange(0, n, UNIT) if t else np.array([s for a, b in w for s in range(a, a + usable((a, b)), UNIT)])
                assert len(starts) == k > 0, (len(starts), k)
                q.put((v, n, starts, np.stack([x[0] for x in r]) if r else np.zeros((0, 2, 224, 224, 3), np.uint8), np.stack([x[1] for x in r]) if r else np.zeros((0, 16), np.float32)))
            except Exception as e: print("FAILED", v, repr(e)[:150], flush=True)
        q.put(None)
    for _ in range(READERS): threading.Thread(target=reader, daemon=True).start()
    ended = done = nu = 0; t0 = time.time()
    while ended < READERS:
        it = q.get()
        if it is None: ended += 1; continue
        v, n, starts, fr, mo = it; x = torch.from_numpy(fr.reshape(-1, 224, 224, 3)).permute(0, 3, 1, 2); ds, cs, ms = part.setdefault(v, ([], [], [])); ms.append(mo)
        with torch.no_grad():
            for j in range(0, len(x), BATCH):
                y = x[j:j + BATCH].cuda().half() / 255
                h = dino(pixel_values=(y - MD) / SD).last_hidden_state
                ds.append(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1).float().cpu()); cs.append(clip(pixel_values=(y - MC) / SC).image_embeds.float().cpu())
        if starts is None: continue
        del part[v]; mo = np.concatenate(ms)
        two = lambda z: torch.cat(z).view(len(starts), len(PICK), -1).mean(1).numpy().astype(np.float16)
        f = {"dino": two(ds), "clip": two(cs)}; assert all(np.isfinite(k).all() for k in f.values()), v
        p = OUT / (v[:-4] + ".tmp.npz"); np.savez(p, **f, motion=mo.astype(np.float16), start=starts, frames=n); os.replace(p, OUT / (v[:-4] + ".npz"))
        done += 1; nu += len(starts)
        if done % 20 == 0: print(f"{time.strftime('%H:%M:%S')} {done}/{len(todo)} videos, {nu} units, {nu / (time.time() - t0):.0f} units/s", flush=True)
    print(f"END {done} videos, {nu} units, {time.time() - t0:.0f}s")


if __name__ == "__main__": main()
