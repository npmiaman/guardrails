"""Fine-tune the person detector on WILDTRACK frames before the published test split (see eval/wildtrack_official.py).

usage: wildtrack_det.py data                        labels from the dataset's boxes; train = frames 0..1595, val = 1600..1795
       wildtrack_det.py train <epochs> [name] [all] [from.pt] [lock=<folder>]
                                             all = also learn from the validation frames (final model only)
                                             lock = GPU lock folder, already taken by the caller, handed over (memory freed too) about once a minute
       wildtrack_det.py norms <in.pt> <out.pt> <frames>    recompute batch-norm averages from training frames (CPU)
The result goes to weights/<name>.pt. Research data (WILDTRACK terms), so for benchmarks only.
"""
import os, shutil, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, "eval")
import wildtrack_official as wt

OUT = Path("data/wildtrack/official/yolo")
W, H = 1920, 1080


def boxes(cam, frame):
    """Boxes a detector could be asked to find: enough of the person in the picture and not hidden behind others."""
    P, out = wt.projection(cam), []
    for p in wt.people(frame):
        v = p["views"][int(cam[1]) - 1]
        if v["xmin"] == -1 and v["xmax"] == -1: continue
        x, y = wt.ground(p); out.append((float((P @ (x, y, 0, 1))[2]), v["xmin"], v["ymin"], v["xmax"], v["ymax"]))
    seen, keep = np.zeros((H // 4, W // 4), bool), []
    for _, x1, y1, x2, y2 in sorted(out):       # nearest first; each one hides what is behind it
        full = max((x2 - x1) * (y2 - y1), 1)
        a, b, c, d = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
        if c - a < 8 or d - b < 16: continue
        s = np.s_[b // 4:max(d // 4, b // 4 + 1), a // 4:max(c // 4, a // 4 + 1)]
        free = 1 - seen[s].mean(); seen[s] = True
        if (c - a) * (d - b) / full >= .25 and free >= .15: keep.append((a, b, c, d))
    return keep


def data():
    n = {}
    for part in ("train", "val"):
        (OUT / f"{part}/images").mkdir(parents=True, exist_ok=True); (OUT / f"{part}/labels").mkdir(exist_ok=True)
    for p in sorted((wt.DIR / "images").glob("C?_*.jpg")):
        cam, f = p.stem[:2], int(p.stem[3:])
        if f in wt.SPLITS["test"]: continue
        part = "val" if f in wt.SPLITS["val"] else "train"
        dst = OUT / part / "images" / p.name
        if not dst.exists(): dst.hardlink_to(p)
        b = boxes(cam, f); n[part] = n.get(part, 0) + 1; n[part + " boxes"] = n.get(part + " boxes", 0) + len(b)
        (OUT / part / "labels" / f"{p.stem}.txt").write_text("".join(
            f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n" for x1, y1, x2, y2 in b))
    root = OUT.resolve().as_posix()
    for name, train in (("split", '["train/images"]'), ("all", '["train/images", "val/images"]')):
        (OUT / f"{name}.yaml").write_text(f'path: {root}\ntrain: {train}\nval: ["val/images"]\nnames: {{0: person}}\n')
    print(n)


def take(lock):
    while True:
        try: return os.mkdir(lock)
        except FileExistsError: time.sleep(.2)


def move(tr, dev):
    """Move everything big the trainer holds on the card: weights, gradients, averaged weights, optimizer state."""
    for net in (tr.model, tr.ema.ema):
        for t in net.parameters():
            g = t.grad; t.grad = None; t.data = t.data.to(dev)
            if g is not None: t.grad = g.to(dev)
        for t in net.buffers(): t.data = t.data.to(dev)
    for st in tr.optimizer.state.values():
        for k, v in st.items():
            if k != "step" and hasattr(v, "to"): st[k] = v.to(dev)


def hand_over(lock, every=52, pause=4.5):
    held, since = [True], [time.time()]
    def turn(tr):
        import torch
        if tr.stop or time.time() - since[0] < every: return
        t = time.time(); move(tr, "cpu"); torch.cuda.empty_cache(); os.rmdir(lock); held[0] = False
        time.sleep(pause); take(lock); held[0] = True; move(tr, tr.device)
        since[0] = time.time(); gone = since[0] - t; tr.train_time_start += gone; tr.epoch_time_start += gone    # waiting is not training time
        print(f"epoch {tr.epoch + 1}: loss {tr.tloss}, {(since[0] - tr.train_time_start) / 60:.1f} min trained, away {gone:.0f} s", flush=True)
    return turn, held


def train(epochs, name, everything, start, lock):
    if not lock: return fit(epochs, name, everything, start, None)
    turn, held = hand_over(lock)
    try: fit(epochs, name, everything, start, turn)
    finally:
        if held[0]: os.rmdir(lock)


def fit(epochs, name, everything, start, turn):
    from ultralytics import YOLO
    m = YOLO(start)
    if turn: m.add_callback("on_train_batch_end", turn)
    # batch 2 and no worker process: 4 GB card, little free memory
    m.train(data=str(OUT / ("all.yaml" if everything else "split.yaml")), epochs=epochs, imgsz=1280, batch=2, nbs=16, workers=0, cache=False,
            optimizer="AdamW", lr0=3e-4, lrf=.05, warmup_epochs=.5, mosaic=0, scale=.3, translate=.1,
            degrees=2, fliplr=.5, erasing=0, plots=False, project=str((OUT / "runs").resolve()), name=name, exist_ok=True,
            val=False, seed=0, verbose=False)
    shutil.copy(OUT / "runs" / name / "weights" / "last.pt", f"weights/{name}.pt"); print("saved", f"weights/{name}.pt")


def norms(src, dst, count):
    """Recompute the batch-norm averages from training frames (never validation or test), on the CPU.

    Needed after training with batch 2 here: the saved averages were wrong, and the detector missed most people with them."""
    import cv2, torch
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox
    y = YOLO(src); net = y.model.float().eval(); files = sorted((OUT / "train/images").glob("*.jpg"))
    for m in net.modules():
        if isinstance(m, torch.nn.BatchNorm2d): m.reset_running_stats(); m.momentum = None; m.train()      # None = plain average over all frames
    for k in np.linspace(0, len(files) - 1, count).astype(int):
        x = LetterBox((1280, 1280), auto=True, stride=32)(image=cv2.imread(str(files[k])))[:, :, ::-1].transpose(2, 0, 1)
        with torch.no_grad(): net(torch.from_numpy(x.copy())[None].float() / 255)
    for m in net.modules():
        if isinstance(m, torch.nn.BatchNorm2d): m.momentum = .03
    net.eval(); y.save(dst); print("saved", dst, "from", count, "training frames")


if __name__ == "__main__":
    a = sys.argv[2:]
    if sys.argv[1] == "data": data()
    elif sys.argv[1] == "norms": norms(a[0], a[1], int(a[2]))
    else: train(int(a[0]), next((x for x in a[1:] if x != "all" and "=" not in x and not x.endswith(".pt")), "wildtrack_yolo11s"), "all" in a,
                next((x for x in a[1:] if x.endswith(".pt")), "weights/yolo11s.pt"),
               next((x[5:] for x in a[1:] if x.startswith("lock=")), None))
