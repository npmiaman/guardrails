"""Fetch part of UVH-26 (Bengaluru CCTV, 14 Indian vehicle types, CC BY 4.0, iisc-aim/UVH-26 on Hugging Face).

3,000 training images with the rare types well represented and 800 random validation images, instead of the whole
90 GB. Each image is shrunk to 1280 px as it arrives (about 1.5 GB in all). usage: get_uvh26.py [val images] [train images] | labels
"""
import json, random, shutil, subprocess, sys, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np

URL, OUT, SEED = "https://huggingface.co/datasets/iisc-aim/UVH-26/resolve/main/", Path("data/uvh26"), 26
RARE = ("Mini-bus", "Tempo-traveller", "LCV", "Van", "Bicycle", "Truck")
LONG, QUALITY = 1280, 92


def fetch(url):
    for _ in range(8):
        r = subprocess.run(["curl", "-sfL", "--connect-timeout", "20", "--speed-limit", "1000", "--speed-time", "30", url], capture_output=True)
        if r.returncode == 0: return r.stdout
        time.sleep(5)
    raise RuntimeError("download failed: " + url)


def labels(split):
    p = OUT / "labels" / f"{split}.json"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        d = fetch(f"{URL}UVH-26-{split.title()}/UVH-26-MV-{split.title()}.json"); json.loads(d); p.write_bytes(d)
    return json.loads(p.read_text(encoding="utf-8"))


def choose(split, coco, n):
    """Validation: random, so scores are fair. Training: half shared between the rare types, the rest random."""
    rng, names = random.Random(SEED), sorted(i["file_name"] for i in coco["images"])
    rng.shuffle(names)
    if split == "val": return names[:n]
    cat, img, having = {c["id"]: c["name"] for c in coco["categories"]}, {i["id"]: i["file_name"] for i in coco["images"]}, defaultdict(set)
    for a in coco["annotations"]: having[cat[a["category_id"]]].add(img[a["image_id"]])
    picked = []
    for c in RARE:
        have = sum(f in having[c] for f in picked)
        picked += [f for f in names if f in having[c] and f not in set(picked)][:max(0, n // 2 // len(RARE) - have)]
    seen = set(picked)
    picked = (picked + [f for f in names if f not in seen])[:n]
    rng.shuffle(picked)                 # so that a download stopped early is still a fair mix
    return picked


def write(split, coco):
    """Labels, scaled, for the images that are here."""
    names = {p.stem for p in (OUT / split).glob("*.jpg") if not p.stem.endswith(".part")}
    ids = {i["id"]: i for i in coco["images"] if Path(i["file_name"]).stem in names}
    scale = {k: min(1, LONG / max(i["width"], i["height"])) for k, i in ids.items()}
    out = {"seed": SEED, "categories": coco["categories"],
           "images": [{"id": k, "file_name": Path(i["file_name"]).stem + ".jpg", "width": round(i["width"] * scale[k]), "height": round(i["height"] * scale[k])}
                      for k, i in ids.items()],
           "annotations": [{**{f: a[f] for f in ("id", "image_id", "category_id", "iscrowd")}, "bbox": [round(v * scale[a["image_id"]], 2) for v in a["bbox"]],
                            "area": a["bbox"][2] * a["bbox"][3] * scale[a["image_id"]] ** 2, "segmentation": []}
                           for a in coco["annotations"] if a["image_id"] in ids]}
    (OUT / f"{split}.json").write_text(json.dumps(out))
    cat = {c["id"]: c["name"] for c in coco["categories"]}
    print(split, len(ids), "images,", len(out["annotations"]), "boxes:", {cat[k]: sum(a["category_id"] == k for a in out["annotations"]) for k in cat}, flush=True)


def main(want):
    listing = json.loads(fetch("https://huggingface.co/api/datasets/iisc-aim/UVH-26"))["siblings"]
    for split, n in want.items():
        if not n: continue
        coco = labels(split); names = choose(split, coco, n)
        where = {s["rfilename"].split("/")[-1]: s["rfilename"] for s in listing if f"-{split.title()}/data" in s["rfilename"]}
        d = OUT / split; d.mkdir(parents=True, exist_ok=True); size = {i["file_name"]: (i["width"], i["height"]) for i in coco["images"]}

        def one(name):
            p = d / (Path(name).stem + ".jpg")
            if p.exists(): return
            while shutil.disk_usage(OUT).free < 30e9: time.sleep(20)          # leave the computer room to work
            try: im = cv2.imdecode(np.frombuffer(fetch(URL + where[name]), np.uint8), cv2.IMREAD_COLOR)
            except RuntimeError as e: return print(e, "- left out", flush=True)
            assert (im.shape[1], im.shape[0]) == size[name], name
            s = min(1, LONG / max(im.shape[:2]))
            im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            tmp = d / (p.stem + ".part.jpg"); cv2.imwrite(str(tmp), im, [cv2.IMWRITE_JPEG_QUALITY, QUALITY]); tmp.replace(p)
        with ThreadPoolExecutor(8) as ex: list(ex.map(one, names))
        write(split, coco)


if __name__ == "__main__":
    if sys.argv[1:2] == ["labels"]:                     # after a download stopped early: use what has arrived
        for s in ("val", "train"): write(s, labels(s))
        sys.exit()
    a = [int(x) for x in sys.argv[1:]]
    main({"val": a[0] if a else 800, "train": a[1] if len(a) > 1 else 3000})
