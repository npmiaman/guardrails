"""People in hard conditions: the whole multi-camera system on the WILDTRACK tuning clip, every camera degraded alike.

Same made-up degradations as eval/conditions.py (seeded, so runs repeat), applied to each picture as the real Camera.read
returns it, so the detector, the look model and the shared ground tracker (site.py) all see the degraded picture. Scored
as eval/wildtrack_e2e.py scores it (mesh following at 0.9): right place (<2 m), wrong place, no fresh position.
Low frame rate: each camera gives a picture at 1 step in k (2 a second -> 2/k a second); only those moments are scored.
Measures only: nothing is tuned here. usage (detector on the GPU, so through the lock):
  python C:/dev/gr/tools/turn.py eval/conditions_people.py [condition ...]     default: all; names as printed, e.g. clean night "1 of 3 frames"
Set GUARDRAILS_DATA if data/, demo/ and weights/ are not in the repo root (default: C:/dev/guardrails when they are missing here).
"""
import os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("GUARDRAILS_DATA") or (ROOT if os.path.isdir(os.path.join(ROOT, "data")) else "C:/dev/guardrails")
names, sys.argv = sys.argv[1:], sys.argv[:1] + ["--fresh"]       # wildtrack_e2e reads sys.argv when imported: no cache
os.chdir(DATA)                                                  # wildtrack_e2e reads data/ and demo/ relative to the working folder
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), ROOT]
from pathlib import Path
import guardrails.vision as V
V.WEIGHTS = Path(DATA) / "weights"
from guardrails.engine import Camera, Engine
import conditions as C
import wildtrack_e2e as e2e

TRUTH = e2e.truth
CONDITIONS = {"clean": (None, 1), **{n: (fn, 1) for n, fn in C.PIXEL.items()}, **{n: (None, k) for n, k in C.DROP.items()}}


def run(fn, k):
    """Whole engine over the clip; each picture goes through fn, and only every k-th step gives one. Returns what the mesh was told."""
    read, step = Camera.read, [0]
    def degraded(cam, t):
        frame = read(cam, t)
        if frame is None or step[0] % k:
            return None
        return fn(frame) if fn else frame
    Camera.read = degraded
    try:
        eng, log = Engine("demo/cameras.json", step_s=0.5, realtime=False), []
        eng.mesh.observe = lambda *a: log.append((*a[:6], dict(a[6])))
        for step[0] in range(len(TRUTH)):
            eng.step(); eng.t += eng.step_s
        assert not eng.faults, eng.faults
    finally:
        Camera.read = read
    return log, eng.graph, eng.mesh.site


def score(found, k):
    """Score only the moments every k-th step, when a picture came in."""
    e2e.truth = [p if i % k == 0 else {} for i, p in enumerate(TRUTH)]
    try:
        return e2e.score(*found, 0.9)
    except ZeroDivisionError:
        return "nobody marked"


if __name__ == "__main__":
    for name in names or CONDITIONS:
        t0, (fn, k) = time.time(), CONDITIONS[name]
        found = run(fn, k)
        print(f"{name:14}", score(found, k), f"| {time.time() - t0:.0f} s", flush=True)
        for drop, k in C.DROP.items() if name == "clean" else ():     # to set beside the low frame rate rows
            print(f"clean, scored on the moments of {drop}:", score(found, k), flush=True)
