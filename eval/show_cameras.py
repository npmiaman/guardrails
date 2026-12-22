"""Run the real system over a site's recordings and make one video of what it saw in every camera, side by side.

People are marked as an operator would, to show how cases move between cameras: in each camera, the first ones in view for 3 s.
Nothing is scored: that needs labels of who is who. Runs the detector, so it uses up a test that is meant to stay unseen.
usage: show_cameras.py <cameras.json> <output folder> [people to mark in each camera, default 2]      needs ffmpeg
"""
import json, subprocess, sys, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, ".")
from guardrails.engine import Engine

config, out, most = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 2
out.mkdir(parents=True, exist_ok=True)
e = Engine(config, realtime=False)
e.audit = out / "audit.log"
e.detector.load(), e.embed.load()
e.background = ThreadPoolExecutor(1)            # vehicle looks beside the rest, as in Engine.run
W, H, cols = 960, 540, 2 if len(e.cameras) > 1 else 1
rows = -(-len(e.cameras) // cols)
film = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W * cols}x{H * rows}", "-r", f"{1 / e.step_s:g}",
                         "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out / "cameras.mp4"], stdin=subprocess.PIPE)
seen, boxes, count, marked, began, steps = defaultdict(lambda: defaultdict(list)), defaultdict(list), Counter(), Counter(), time.time(), 0
while not all(c.done for c in e.cameras.values()):
    e.step(); steps += 1
    wall = np.zeros((H * rows, W * cols, 3), np.uint8)
    for n, cam in enumerate(e.cameras.values()):
        for tid in cam.boxes:
            tr = cam.tracks[tid]; seen[cam.id][tr["kind"], tid].append(round(e.t, 1)); boxes[f"{cam.id} {tr['kind']} {tid}"].append([round(e.t, 1), *map(int, cam.boxes[tid]["box"])]); count[cam.id, tr["kind"]] += 1
            if tr["kind"] == "person" and marked[cam.id] < most and e.t - tr["first"] >= 3 and (cam.id, tid) not in e.mesh.claimed:
                with e.lock: e._open(cam.id, tid, "shown by eval/show_cameras.py")
                marked[cam.id] += 1
        if (jpeg := cam.picture()):
            y, x = n // cols * H, n % cols * W
            wall[y:y + H, x:x + W] = cv2.resize(cv2.imdecode(np.frombuffer(jpeg, np.uint8), 1), (W, H))
            cv2.putText(wall, f"{cam.id}  {e.t:.1f} s", (x + 12, y + 30), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 0, 0), 4)
            cv2.putText(wall, f"{cam.id}  {e.t:.1f} s", (x + 12, y + 30), cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 2)
    film.stdin.write(wall.tobytes()); e.t += e.step_s
film.stdin.close(); film.wait(); e.background.shutdown()
took = time.time() - began
print(f"{steps} steps, {e.t:.0f} s of film in {took:.0f} s: {steps * len(e.cameras) / took:.1f} pictures a second over {len(e.cameras)} cameras")
for cam, tracks in seen.items():
    for kind in ("person", "vehicle"):
        long = [k for k, t in tracks.items() if k[0] == kind and t[-1] - t[0] >= 2]
        print(f"{cam}: {count[cam, kind] / steps:.1f} {kind} boxes a picture, {sum(k[0] == kind for k in tracks)} tracks, {len(long)} of them 2 s or longer")
site = [c.id for c in e.cameras.values() if c.ground.H is not None]
both = {k for a in site for b in site if a < b for k in set(seen[a]) & set(seen[b])}
print("seen by several calibrated cameras under one number:", dict(Counter(kind for kind, _ in both)) or "nobody")
for c in e.mesh.cases.values():
    print(f"case {c.id} ({c.kind}, {c.status}):", " -> ".join(f"{h['cam']} #{h['track']} {h['first']:.0f}-{h['last']:.0f} s p={h['p']:.2f}" for h in c.trail),
          "| suggested:", [f"{cam} #{t} p={s['p']:.2f}" for cam, t, s in e.mesh.suggestions(c)] if c.status == "tracking" else [])
print("faults:", list(e.faults.values()) or "none")
(out / "tracks.json").write_text(json.dumps(boxes))         # "camera kind number": [[t, x1, y1, x2, y2], ...]
(out / "state.json").write_text(json.dumps(e.state(), indent=1))
