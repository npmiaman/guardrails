"""Fetch 1,709 text-labelled Indian plate crops into data/plates/zenitsu for eval/plates_eval.py.

Source: huggingface.co/datasets/zenitsu09/indian-number-plate (public, 6 MB, no licence stated).
Needs pyarrow (pip install pyarrow), which nothing else here uses. usage: .venv/bin/python -I eval/get_plates.py
"""
import json, subprocess
from pathlib import Path
import cv2, numpy as np, pyarrow.parquet as pq
URL = "https://huggingface.co/datasets/zenitsu09/indian-number-plate/resolve/main/data/train-00000-of-00001.parquet"
out = Path("data/plates/zenitsu"); out.mkdir(parents=True, exist_ok=True)
raw = out / "train.parquet"
if not raw.exists():
    subprocess.run(["curl", "-sfL", "--retry", "5", "-o", str(raw) + ".part", URL], check=True)
    Path(str(raw) + ".part").rename(raw)
labels = []
for i, row in enumerate(pq.read_table(raw, columns=["image", "plate_text"]).to_pylist()):
    im = cv2.imdecode(np.frombuffer(row["image"]["bytes"], np.uint8), cv2.IMREAD_COLOR)
    if im is None or not row["plate_text"]: continue
    name = f"{i:05d}.png"; cv2.imwrite(str(out / name), im)          # our own file names, never the dataset's
    labels.append({"file": name, "text": row["plate_text"]})
json.dump(labels, open(out / "labels.json", "w"))
print(len(labels), "plates")
