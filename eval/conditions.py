"""Vehicle tracking in hard conditions: night, rain, motion blur, low frame rate, heavy compression.

Takes one labelled UA-DETRAC video (eval/get_traffic.py), makes degraded copies in memory, runs the detector and the
uncalibrated camera tracker on each exactly as eval/traffic_tracking.py does, and scores IDF1 / MOTA next to the clean copy.
Measures only: nothing is tuned here. usage (detector on the GPU, so through the lock):
  python C:/dev/gr/tools/turn.py eval/conditions.py [video] [frames]      defaults: detrac_64_MVI_39271, first 150 frames
Set GUARDRAILS_DATA if data/ and weights/ are not in the repo root (default: C:/dev/guardrails when they are missing here).
"""
import os, sys
import cv2, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---- degradations: frame (H, W, 3) uint8 BGR -> same shape and type. Seeded, so runs repeat. ----

def night(img, gain=0.3, gamma=1.6, noise=6.0, seed=0):
    """Dark street: gamma curve, less light, then sensor noise (stronger in relative terms since the signal is small)."""
    x = (img.astype(np.float32) / 255) ** gamma * gain * 255
    x += np.random.default_rng(seed).normal(0, noise, img.shape)
    return np.clip(x, 0, 255).astype(np.uint8)


def rain(img, drops=900, length=18, slant=4, alpha=0.55, seed=0):
    """Bright thin streaks over the scene, then a slight blur (water on the lens and in the air)."""
    rng, h, w = np.random.default_rng(seed), img.shape[0], img.shape[1]
    layer = np.zeros((h, w), np.uint8)
    for x, y, l in zip(rng.integers(0, w, drops), rng.integers(0, h, drops), rng.integers(length // 2, length + 1, drops)):
        cv2.line(layer, (int(x), int(y)), (int(x + slant), int(y + l)), 200, 1)
    layer = cv2.blur(layer, (3, 3)).astype(np.float32)[..., None] / 255 * alpha
    out = img.astype(np.float32) * (1 - layer) + 220 * layer
    return cv2.GaussianBlur(np.clip(out, 0, 255).astype(np.uint8), (5, 5), 1.0)


def motion_blur(img, size=15):
    """Horizontal smear of `size` pixels, as from a slow shutter on passing traffic."""
    k = np.zeros((size, size), np.float32); k[size // 2] = 1 / size
    return cv2.filter2D(img, -1, k)


def jpeg(img, quality=8):
    """Heavy compression, as from a camera streaming at a low bit rate."""
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def keep_every(items, k):
    """Low frame rate: keep frames 0, k, 2k, ..."""
    return list(items)[::k]


PIXEL = {"night": night, "rain": rain, "motion blur": motion_blur, "jpeg q20": lambda f: jpeg(f, 20), "jpeg q8": jpeg}
DROP = {"1 of 3 frames": 3, "1 of 5 frames": 5}


def main(video="detrac_64_MVI_39271", n=150):
    data = os.environ.get("GUARDRAILS_DATA") or (ROOT if os.path.isdir(os.path.join(ROOT, "data")) else "C:/dev/guardrails")
    os.chdir(data)          # traffic_tracking reads labels from data/ relative to the working folder
    sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), ROOT]
    from pathlib import Path
    import guardrails.vision as V
    import traffic_tracking as T
    from motmetrics_small import summary
    V.WEIGHTS = Path(data) / "weights"
    det = V.Detector()
    pics = list(T.pictures(video))[:n]
    rows = lambda found: np.array([[*b[2], b[1], 0 if b[0] == "person" else 2] for b in found], float).reshape(-1, 6)

    def detect(frames):
        out = []
        for k in range(0, len(frames), 8):
            out += det.batch(frames[k:k + 8])
        return out

    def score(idx, found):
        return summary([T.run(video, [{"i": i, "coco": rows(f)} for i, f in zip(idx, found)], "coco")])

    idx, imgs = [i for i, _ in pics], [f for _, f in pics]
    clean = detect(imgs)
    res = {"clean": score(idx, clean)}
    for name, k in DROP.items():            # same pictures, fewer of them: the detector sees nothing new
        res[name] = score(keep_every(idx, k), keep_every(clean, k))
    for name, fn in PIXEL.items():
        res[name] = score(idx, detect([fn(f) for f in imgs]))
        print(name, "done", flush=True)
    base = res["clean"]
    print(f"\n{video}, first {len(idx)} labelled frames (5 fps), ordinary camera (yolo11s, vehicles from 64 px)\n")
    print("| Condition | IDF1 | MOTA | Found (recall) | ID switches | IDF1 vs clean |\n|---|---|---|---|---|---|")
    for name, s in res.items():
        d = "" if name == "clean" else f"{(s['IDF1'] - base['IDF1']) * 100:+.1f} pts"
        print(f"| {name} | {s['IDF1']:.1%} | {s['MOTA']:.1%} | {s['recall']:.1%} | {s['ID switches']} | {d} |")


if __name__ == "__main__":
    main(*sys.argv[1:2], *(int(a) for a in sys.argv[2:3]))
