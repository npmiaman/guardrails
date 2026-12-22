"""Frame feature extraction: DINOv2-small (Apache-2.0) CLS+meanpatch + 4x4 motion-energy grid, at FPS."""
import cv2, numpy as np, torch
FPS = 5.0
SIZE = 224
BB = "weights/crime_dinov2_small"
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)
DIM = 768 + 16

def device():
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"

def load_backbone(dev=None):
    from transformers import AutoModel
    dev = dev or device()
    m = AutoModel.from_pretrained(BB).to(dev).eval().half() if dev != "cpu" else AutoModel.from_pretrained(BB).eval()
    return m, dev

def read_frames(path, fps=FPS, max_s=None):
    """Decode, sample at ~fps. Returns list of BGR frames (resized to SIZExSIZE)."""
    cap = cv2.VideoCapture(path)
    src = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if not (1 <= src <= 120): src = 25.0
    step = src / fps; out = []; i = 0; nxt = 0.0
    while True:
        ok = cap.grab()
        if not ok: break
        if i >= nxt:
            ok, f = cap.retrieve()
            if not ok: break
            out.append(cv2.resize(f, (SIZE, SIZE), interpolation=cv2.INTER_AREA)); nxt += step
            if max_s and len(out) >= max_s * fps: break
        i += 1
    cap.release()
    return out

def motion_grid(frames):
    """frames: list of SIZExSIZE BGR. Mean abs diff to previous frame on 4x4 grid -> (T,16)."""
    g = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]).astype(np.float32)
    d = np.zeros_like(g); d[1:] = np.abs(g[1:] - g[:-1]); d[0] = d[1] if len(d) > 1 else 0
    T = len(g); s = SIZE // 4
    return d.reshape(T, 4, s, 4, s).mean((2, 4)).reshape(T, 16) / 32.0

@torch.no_grad()
def embed(frames, model, dev, bs=32):
    """BGR frames (SIZExSIZE) -> (T, DIM) float16"""
    if not frames: return np.zeros((0, DIM), np.float16)
    x = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames]).astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    x = torch.from_numpy(x).permute(0, 3, 1, 2)
    outs = []
    for i in range(0, len(x), bs):
        b = x[i:i + bs].to(dev)
        if dev != "cpu": b = b.half()
        h = model(pixel_values=b).last_hidden_state
        outs.append(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1).float().cpu().numpy())
    e = np.concatenate(outs)
    return np.concatenate([e, motion_grid(frames)], 1).astype(np.float16)
