"""Real street footage for the crime map's camera views, made from the MEVA clips.

usage: python scripts/make_footage.py <meva folder> [camera ...]

The meva folder is the one Guardrails' eval/get_meva.py fills (data/meva): G436.mp4 and the rest, with meta/*.yml
beside them. The detector weights are read from Guardrails' weights/yolo11s.pt.
Writes public/footage/<camera>.mp4, posters and footage.json. Those files stay out of git.

Every person and vehicle is blurred: the ones the MEVA annotations mark, and any the detector finds, padded and held
for half a second after the last sighting. The map uses these as its camera views. Nobody in them is marked.
Needs OpenCV, PyYAML and Ultralytics (Guardrails' environment has them) and ffmpeg.
"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

# The cut in get_meva.py starts at 17:00:55, and each clip's name says how many seconds past 17:00 it starts.
START = {"G436": 54 * 30, "G341": 50 * 30, "G424": 49 * 30, "G336": 49 * 30}
SECONDS, SOURCE_FPS, FPS = 85, 30, 15
W, H = 960, 540
PAD, HOLD = 0.3, FPS // 2
COCO = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
OUT = Path(__file__).resolve().parent.parent / "public" / "footage"
CREDIT = ('"Multiview Extended Video with Activities" (MEVA) dataset by Kitware Inc. and the Intelligence Advanced Research '
          "Projects Activity (IARPA), CC BY 4.0, https://creativecommons.org/licenses/by/4.0/. Cut, scaled down, and every "
          "person and vehicle blurred.")


def load(path):
    with open(path, encoding="utf-8") as f:
        return yaml.load(f, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)) or []


def annotations(meta: Path, cam: str, sx: float, sy: float):
    """Boxes by clip frame (at FPS), with each track's kind, and the activities in the cut."""
    first, frames = START[cam], SECONDS * SOURCE_FPS
    kinds = {t["types"]["id1"]: next(iter(t["types"]["cset3"])) for t in load(meta / f"{cam}.types.yml") if "types" in t}
    boxes: dict[int, list] = {}
    tracks: dict[int, list] = {}
    for g in load(meta / f"{cam}.geom.yml"):
        if "geom" not in g:
            continue
        f = g["geom"]["ts0"] - first
        if not 0 <= f < frames or f % (SOURCE_FPS // FPS):
            continue
        x1, y1, x2, y2 = (float(v) for v in g["geom"]["g0"].split())
        box = (x1 * sx, y1 * sy, x2 * sx, y2 * sy)
        k = f // (SOURCE_FPS // FPS)
        boxes.setdefault(k, []).append(box)
        tracks.setdefault(g["geom"]["id1"], []).append((k, box))
    acts = []
    for a in load(meta / f"{cam}.activities.yml"):
        if "act" not in a:
            continue
        f0, f1 = a["act"]["timespan"][0]["tsr0"]
        if f1 > first and f0 < first + frames:
            acts.append({"kind": next(iter(a["act"]["act2"])), "from": round(max(0, f0 - first) / SOURCE_FPS, 2),
                         "to": round(min(frames, f1 - first) / SOURCE_FPS, 2), "actors": [x["id1"] for x in a["act"]["actors"]]})
    return boxes, tracks, kinds, acts


def blur(frame, box):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    x1, y1 = max(0, int(x1 - w * PAD)), max(0, int(y1 - h * PAD))
    x2, y2 = min(W, int(x2 + w * PAD)), min(H, int(y2 + h * PAD))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return
    part = frame[y1:y2, x1:x2]
    small = cv2.resize(part, (max(1, (x2 - x1) // 10), max(1, (y2 - y1) // 10)), interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR), (0, 0), 3)
    # An oval fading out at its edge looks like a camera's privacy blur, not a pasted square. With the padding,
    # the oval still covers the whole box: its corners sit at about 0.88 of the oval's radius.
    mask = np.zeros((y2 - y1, x2 - x1), np.float32)
    cv2.ellipse(mask, ((x2 - x1) // 2, (y2 - y1) // 2), (max(1, (x2 - x1) // 2), max(1, (y2 - y1) // 2)), 0, 0, 360, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), max(1.0, min(x2 - x1, y2 - y1) * 0.04))[..., None]
    frame[y1:y2, x1:x2] = (blurred * mask + part * (1 - mask)).astype(np.uint8)


def make(meva: Path, cam: str):
    from ultralytics import YOLO
    model = YOLO(WEIGHTS)
    video = cv2.VideoCapture(str(meva / f"{cam}.mp4"))
    sw, sh = video.get(cv2.CAP_PROP_FRAME_WIDTH), video.get(cv2.CAP_PROP_FRAME_HEIGHT)
    boxes, tracks, kinds, acts = annotations(meva / "meta", cam, W / sw, H / sh)
    out = OUT / f"{cam}.mp4"
    encoder = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
         "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "27", "-g", str(FPS), "-pix_fmt", "yuv420p", "-movflags", "+faststart",
         "-threads", "2", str(out)], stdin=subprocess.PIPE)
    held: list[tuple[int, tuple]] = []
    found = labelled = 0
    k = 0
    while k < SECONDS * FPS:
        ok, frame = video.read()
        if not ok:
            break
        for _ in range(SOURCE_FPS // FPS - 1):
            video.grab()
        frame = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
        result = model.predict(frame, imgsz=960, conf=0.12, classes=list(COCO), verbose=False)[0]
        detected = [tuple(float(v) for v in b) for b in result.boxes.xyxy.tolist()]
        found += len(detected)
        labelled += len(boxes.get(k, []))
        held = [(until, b) for until, b in held if until >= k] + [(k + HOLD, b) for b in detected + boxes.get(k, [])]
        for _, b in held:
            blur(frame, b)
        encoder.stdin.write(frame.tobytes())
        if k % (FPS * 5) == 0:
            cv2.imwrite(str(OUT / f"{cam}-{k // FPS:02d}.jpg"), cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 70])
            print(f"{cam} {k // FPS:2d} s, {len(detected)} found, {len(boxes.get(k, []))} labelled", flush=True)
        k += 1
    encoder.stdin.close()
    encoder.wait()
    video.release()
    if encoder.returncode or k < SECONDS * FPS:
        sys.exit(f"{cam}: stopped at frame {k}")
    print(f"{cam}: {k} frames, {found} detector boxes, {labelled} labelled boxes", flush=True)
    return {"source": "meva", "kind": "street", "seconds": SECONDS, "activities": [{k: v for k, v in a.items() if k != "actors"} for a in acts]}


WEIGHTS = ""

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    meva = Path(sys.argv[1])
    # Guardrails keeps its weights two folders up from data/meva.
    WEIGHTS = str(meva.resolve().parent.parent / "weights" / "yolo11s.pt")
    OUT.mkdir(parents=True, exist_ok=True)
    index = OUT / "footage.json"
    known = json.loads(index.read_text(encoding="utf-8")) if index.exists() else {"clips": {}}
    known.setdefault("credits", {})["meva"] = CREDIT
    for cam in sys.argv[2:] or list(START):
        known["clips"][cam] = make(meva, cam)
        index.write_text(json.dumps(known, indent=1), encoding="utf-8")
