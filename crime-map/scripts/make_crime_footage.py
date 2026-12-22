"""Real CCTV of crimes for the crime map's cases, from the UCF-Crime research dataset.

usage: python scripts/make_crime_footage.py <guardrails folder>

Downloads a few of UCF-Crime's test videos of each kind of crime the sample holds (about 480 MB) from
huggingface.co/datasets/mteb/ucf-crime into .footage-src/, cuts each to the annotated crime and what follows it,
blurs the heads of everybody the detector finds (on the processor, as the graphics card may be busy), and writes public/footage/ucf-<name>.mp4 with posters, listed in
public/footage/footage.json. Neither folder goes into git. Run make_footage.py first for the street cameras.

Left out on purpose: Abuse, Assault, Explosion, Shooting and Arson, which show people badly hurt or killed.
Sultani, Chen and Shah, "Real-world Anomaly Detection in Surveillance Videos", CVPR 2018. For research use.
Needs OpenCV, Ultralytics (Guardrails' environment has both), ffmpeg and curl.
"""
import json
import subprocess
import sys
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent.parent
SRC, OUT = HERE / ".footage-src", HERE / "public" / "footage"
REPO = "https://huggingface.co/datasets/mteb/ucf-crime/resolve/main/"
# The smallest annotated test videos of each kind, so the download stays small.
TAKE = {"Stealing": 4, "Shoplifting": 5, "Burglary": 6, "Robbery": 5, "Vandalism": 3, "Fighting": 3, "Arrest": 3}
BEFORE, AFTER, LONGEST = 3, 25, 75
W = 640
CREDIT = ('UCF-Crime dataset: W. Sultani, C. Chen and M. Shah, "Real-world Anomaly Detection in Surveillance Videos", CVPR 2018. '
          "For research use. Cut, scaled and heads blurred.")


def listing(guardrails: Path):
    files = json.loads(subprocess.run(["curl", "-sfL", "-m", "60", "https://huggingface.co/api/datasets/mteb/ucf-crime?blobs=true"],
                                      capture_output=True, check=True).stdout)
    where = {s["rfilename"].split("/")[-1]: (s["rfilename"], s.get("size") or 0) for s in files["siblings"]}
    notes = guardrails / "data" / "crime" / "ucf_meta" / "Temporal_Anomaly_Annotation_for_Testing_Videos.txt"
    chosen = []
    for kind, count in TAKE.items():
        rows = [r.split() for r in notes.read_text().splitlines() if r.split()[1:2] == [kind] and r.split()[0] in where]
        rows.sort(key=lambda r: where[r[0]][1])
        chosen += [(r[0], kind, int(r[2]), int(r[3]), int(r[4]), int(r[5]), *where[r[0]]) for r in rows[:count]]
    return chosen


def people(frame, model):
    """Boxes round each person. The videos are 320 by 240 at most, so a small size loses nothing."""
    return model.predict(frame, imgsz=416, conf=0.15, classes=[0], device="cpu", verbose=False)[0].boxes.xyxy.tolist()


def heads(frame, found):
    """Blurs the top of each person, where the head is, padded."""
    h, w = frame.shape[:2]
    for x1, y1, x2, y2 in found:
        bw, bh = x2 - x1, y2 - y1
        top, bottom = max(0, int(y1 - bh * 0.06)), min(h, int(y1 + bh * 0.32))
        left, right = max(0, int(x1 - bw * 0.1)), min(w, int(x2 + bw * 0.1))
        if right - left > 2 and bottom - top > 2:
            part = frame[top:bottom, left:right]
            small = cv2.resize(part, (max(1, (right - left) // 8), max(1, (bottom - top) // 8)), interpolation=cv2.INTER_AREA)
            frame[top:bottom, left:right] = cv2.GaussianBlur(cv2.resize(small, (right - left, bottom - top)), (0, 0), 2)


def make(model, name, kind, a0, a1, b0, b1, path):
    video = cv2.VideoCapture(str(SRC / name))
    fps = video.get(cv2.CAP_PROP_FPS) or 30
    total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    end = b1 if b1 > 0 else a1
    first = max(0, int(a0 - BEFORE * fps))
    last = min(total, int(end + AFTER * fps), int(first + LONGEST * fps))
    sw, sh = video.get(cv2.CAP_PROP_FRAME_WIDTH), video.get(cv2.CAP_PROP_FRAME_HEIGHT)
    size = (W, int(round(W * sh / sw / 2)) * 2)
    stem = "ucf-" + name.replace("_x264.mp4", "").lower()
    encoder = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}", "-r", f"{fps:.3f}", "-i", "-",
         "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "26", "-g", str(int(fps // 2)), "-pix_fmt", "yuv420p", "-movflags", "+faststart",
         "-threads", "2", str(OUT / f"{stem}.mp4")], stdin=subprocess.PIPE)
    video.set(cv2.CAP_PROP_POS_FRAMES, first)
    recent: list[list] = []
    for k in range(last - first):
        ok, frame = video.read()
        if not ok:
            break
        frame = cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)
        # Looks every other frame, and blurs where people were in the last two looks too.
        if k % 2 == 0:
            recent = [people(frame, model)] + recent[:1]
        heads(frame, [b for found in recent for b in found])
        encoder.stdin.write(frame.tobytes())
        if k % int(fps * 5) == 0:
            cv2.imwrite(str(OUT / f"{stem}-{int(k / fps):02d}.jpg"), cv2.resize(frame, (320, int(320 * size[1] / size[0]))), [cv2.IMWRITE_JPEG_QUALITY, 70])
    encoder.stdin.close()
    encoder.wait()
    video.release()
    seconds = round((k + 1) / fps, 2)
    print(f"{stem}: {kind}, {seconds} s", flush=True)
    return stem, {"source": "ucf", "kind": kind, "seconds": seconds,
                  "crime": [round((a0 - first) / fps, 2), round(min(end - first, last - first) / fps, 2)], "from": path}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    guardrails = Path(sys.argv[1])
    SRC.mkdir(exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    chosen = listing(guardrails)
    print(f"{len(chosen)} videos, {sum(c[7] for c in chosen) / 1e6:.0f} MB", flush=True)
    for name, *_, path, size in chosen:
        if not (SRC / name).exists() or (SRC / name).stat().st_size != size:
            subprocess.run(["curl", "-sfL", "--retry", "5", "-C", "-", "-o", str(SRC / name), REPO + path], check=True)
    from ultralytics import YOLO
    model = YOLO(str(guardrails / "weights" / "yolo11s.pt"))
    index = OUT / "footage.json"
    known = json.loads(index.read_text(encoding="utf-8")) if index.exists() else {"clips": {}}
    known.setdefault("credits", {})["ucf"] = CREDIT
    for name, kind, a0, a1, b0, b1, path, _ in chosen:
        done = "ucf-" + name.replace("_x264.mp4", "").lower()
        if done in known["clips"] and (OUT / f"{done}.mp4").exists():
            continue
        stem, clip = make(model, name, kind, a0, a1, b0, b1, path)
        known["clips"][stem] = clip
        index.write_text(json.dumps(known, indent=1), encoding="utf-8")
