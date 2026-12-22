"""What does one camera that runs late cost, and does "delay_s" repair it? WILDTRACK tuning clip, whole engine.

The late camera gets a recording with that much extra at the start, read by the real Camera.read. Uses what
`compare_looks.py frames` and `compare_looks.py looks cur=weights/osnet_ain_msmt17_safe.pt` saved, so no graphics card is needed.
The clip has 2 pictures a second, so only delays of half a second and its multiples can be tried.
usage: late_camera.py <camera or none> <seconds late> <delay_s in the config> [variation, 0 = boxes as found]      GUARDRAILS_DATA, LOOKS_OUT: see compare_looks.py
"""
import sys
from types import SimpleNamespace
import numpy as np
cam_id, late, told, seed = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 0
sys.argv = sys.argv[:1]
import compare_looks as cl          # moves to the data folder
from guardrails.engine import Camera
import wildtrack_e2e as e2e

e2e.truth = cl.truth("tuning")
eng, ok = cl.engine("tuning"), np.load(cl.OUT / "tuning_ok.npy")
shape = np.load(cl.OUT / "tuning.npy", mmap_mode="r").shape[2:]
dets = cl.moved("tuning", seed, shape[:2])
vecs = dict(zip(cl.people(dets), np.load(cl.OUT / f"tuning_{seed}_cur.npy")))
blank, shown, log = [np.zeros(shape, np.uint8) for _ in eng.cameras], {}, []      # shown: camera -> which picture of the clip it is at


def recording(c, extra):
    """Pictures of the clip after `extra` empty ones; only their number matters, the picture itself is blank."""
    at = [0]
    def grab():
        at[0] += 1
        return at[0] <= len(dets) + extra
    def read():
        shown[c] = at[0] - extra
        good = grab()
        return good, blank[c] if good else None
    return SimpleNamespace(grab=grab, read=read)


for c, cam in enumerate(eng.cameras.values()):
    is_late = cam.id == cam_id
    cam.cap, cam.fps, cam.delay = recording(c, round(late * 2) if is_late else 0), 2, told if is_late else 0.
    def read(t, c=c, cam=cam):
        frame = Camera.read(cam, t)
        return frame if frame is not None and shown[c] >= 0 and ok[shown[c], c] else None
    cam.read = read
start = [b.ctypes.data for b in blank]


def where(crop):
    a = crop.ctypes.data
    c = next(c for c, s in enumerate(start) if s <= a < s + blank[c].nbytes)
    y, x = divmod((a - start[c]) // 3, shape[1])
    return shown[c], c, (x, y, x + crop.shape[1], y + crop.shape[0])


eng.detector = SimpleNamespace(batch=lambda frames: [dets[shown[c]][c] for f in frames for c, b in enumerate(blank) if b is f])
eng.embed = lambda kind, crops: [vecs[where(c)] if kind == "person" else np.zeros(8, np.float32) for c in crops]
eng.mesh.observe = lambda *a: log.append((*a[:6], dict(a[6])))
for _ in e2e.truth:
    eng.step(); eng.t += cl.STEP
assert not eng.faults, eng.faults
print(f"{cam_id} late by {late:g} s, delay_s {told:g}, variation {seed}:", e2e.score(log, eng.graph, eng.mesh.site, 0.9), flush=True)
