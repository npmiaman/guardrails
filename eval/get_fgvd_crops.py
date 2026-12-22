"""Crop the labelled cars out of FGVD (Indian road scenes with make and model, CC BY 4.0) for eval/carmodel_eval.py.

Get IDD_FGVD.tar.gz (2.8 GB) from https://zenodo.org/records/7488960 first. The archive is read as a stream and never
unpacked. Writes data/carmodels/fgvd/crops/*.jpg and crops.csv.
usage: python -I eval/get_fgvd_crops.py [archive]
"""
import csv, sys, tarfile
import xml.etree.ElementTree as ET
from pathlib import Path
import cv2, numpy as np
OUT = Path("data/carmodels/fgvd")


def main():
    crops = OUT / "crops"; crops.mkdir(parents=True, exist_ok=True)
    boxes, images, rows = {}, {}, []

    def cut(key, img):
        source, objs = boxes[key]; H, W = img.shape[:2]
        for i, (name, x1, y1, x2, y2) in enumerate(objs):
            mx, my = .05 * (x2 - x1), .05 * (y2 - y1)
            c = img[max(0, int(y1 - my)):min(H, int(y2 + my)), max(0, int(x1 - mx)):min(W, int(x2 + mx))]
            if min(c.shape[:2]) < 16: continue
            f = f"{key[0]}_{key[1]}_{i}.jpg"; cv2.imwrite(str(crops / f), c, [cv2.IMWRITE_JPEG_QUALITY, 95])
            rows.append([f, key[0], source, name, round(x2 - x1), round(y2 - y1), W, H])

    with tarfile.open(sys.argv[1] if len(sys.argv) > 1 else OUT / "IDD_FGVD.tar.gz", "r|gz") as tar:
        for m in tar:
            parts = m.name.split("/")
            if not m.isfile() or len(parts) != 4 or m.size > 20e6: continue
            key = (parts[1], Path(parts[3]).stem)
            if m.name.endswith(".xml"):
                root = ET.fromstring(tar.extractfile(m).read())
                boxes[key] = root.findtext("filename"), [(o.findtext("name"), *(float(o.findtext("bndbox/" + k)) for k in ("xmin", "ymin", "xmax", "ymax")))
                                                        for o in root.iter("object") if o.findtext("name", "").lower().startswith("car")]
                if key in images: cut(key, cv2.imdecode(images.pop(key), 1))
            elif m.name.lower().endswith((".jpg", ".png", ".jpeg")):
                raw = np.frombuffer(tar.extractfile(m).read(), np.uint8)
                if key in boxes: cut(key, cv2.imdecode(raw, 1)) if boxes[key][1] else None
                else: images[key] = raw
    with open(OUT / "crops.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["file", "split", "source", "name", "w", "h", "img_w", "img_h"]); w.writerows(rows)
    print(len(boxes), "scenes,", len(rows), "cars,", len(images), "images without labels")


if __name__ == "__main__":
    main()
