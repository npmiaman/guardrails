"""Embed Market-1501 once and cache to data/market_{split}.npz
usage: market_features.py [weights file] [output folder], to try another model without touching the cached vectors"""
import sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np, torch
sys.path.insert(0, ".")
from guardrails.osnet_ain import osnet_ain_x1_0
weights = sys.argv[1] if len(sys.argv) > 1 else "weights/osnet_ain_msmt17_safe.pt"
to = Path(sys.argv[2] if len(sys.argv) > 2 else "data"); to.mkdir(parents=True, exist_ok=True)
dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
net = osnet_ain_x1_0(num_classes=1, pretrained=False)
r = net.load_state_dict(torch.load(weights, weights_only=True), strict=False)
assert all("classifier" in k for k in r.missing_keys) and not r.unexpected_keys, r
net.eval().to(dev)
M, S = np.array([.485, .456, .406], np.float32), np.array([.229, .224, .225], np.float32)
def load(p): return ((cv2.cvtColor(cv2.resize(cv2.imread(str(p)), (128, 256)), cv2.COLOR_BGR2RGB) / 255. - M) / S).astype(np.float32)
root = Path("data/market/Market-1501-v15.09.15")
for split in ("query", "bounding_box_test", "bounding_box_train"):
    t, ps, out = time.time(), sorted((root / split).glob("*.jpg")), []
    with ThreadPoolExecutor(6) as ex, torch.no_grad():
        for i in range(0, len(ps), 128):
            x = torch.from_numpy(np.stack(list(ex.map(load, ps[i:i+128])))).permute(0, 3, 1, 2).to(dev)
            out.append(torch.nn.functional.normalize(net(x), dim=1).cpu().numpy())
    np.savez(to / f"market_{split}.npz", f=np.concatenate(out), n=np.array([p.name for p in ps]))
    print(split, len(ps), f"{time.time()-t:.0f}s", flush=True)
