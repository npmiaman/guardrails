"""Turn car crops into SigLIP image vectors, at full size and shrunk to CCTV widths, for eval/carmodel_eval.py.

usage: python eval/carmodel_embed.py fgvd|commons|text      (writes data/carmodels/<name>.npz; text is the label vectors)
"""
import csv, json, sys, time
from pathlib import Path
import cv2, numpy as np, torch
ROOT = Path("data/carmodels")
DEVICE, KIND = ("cuda", torch.float16) if torch.cuda.is_available() else ("cpu", torch.float32)
SIZES = (0, 200, 100, 60)     # crop width in pixels, 0 is as photographed


def shrink(img, width):
    """What a car this many pixels wide looks like on CCTV: small, a little soft, and compressed."""
    h, w = img.shape[:2]
    if width and w > width: img = cv2.resize(img, (width, max(8, round(h * width / w))), interpolation=cv2.INTER_AREA)
    if width: img = cv2.imdecode(cv2.imencode(".jpg", cv2.GaussianBlur(img, (0, 0), .7), [cv2.IMWRITE_JPEG_QUALITY, 40])[1], 1)
    return img


def fgvd():
    for r in csv.DictReader(open(ROOT / "fgvd/crops.csv", encoding="utf-8")):
        yield r["file"], r["name"], r["split"], cv2.imread(str(ROOT / "fgvd/crops" / r["file"]))


def commons_boxes():
    """The largest car in each photo, or None if none fills enough of it to be the subject. Saved as it goes, so a run can resume."""
    path = ROOT / "commons_boxes.jsonl"; done = dict(map(json.loads, open(path, encoding="utf-8"))) if path.exists() else {}
    left = [f for f in sorted((ROOT / "commons").glob("*/*/*.jpg")) if f.relative_to(ROOT / "commons").as_posix() not in done]
    if left:
        from ultralytics import YOLO
        det = YOLO("weights/yolo11s.pt")
        with open(path, "a", encoding="utf-8") as out:
            for f in left:
                b = det.predict(cv2.imread(str(f)), classes=[2, 5, 7], conf=.4, imgsz=640, device=DEVICE, verbose=False)[0].boxes.xyxy.cpu().numpy()
                b = b[np.argmax((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))].astype(int).tolist() if len(b) else None
                key = f.relative_to(ROOT / "commons").as_posix(); done[key] = b if b and b[2] - b[0] >= 200 else None
                out.write(json.dumps([key, done[key]]) + "\n"); out.flush()
    return [(ROOT / "commons" / k, *b) for k, b in sorted(done.items()) if b]          # the detector is freed here: one model in memory at a time


def commons(found):
    for f, x1, y1, x2, y2 in found:
        yield f"{f.parent.parent.name}/{f.parent.name}/{f.name}", f"{f.parent.parent.name}|{f.parent.name}", "commons", cv2.imread(str(f))[y1:y2, x1:x2]


@torch.inference_mode()
def text():
    """One vector per brand and model, as SigLIP was trained to read it: padded to the full length."""
    from tokenizers import Tokenizer
    from transformers import SiglipTextModel
    from carmodel_eval import label
    names = {label(r["name"]) for r in csv.DictReader(open(ROOT / "fgvd/crops.csv", encoding="utf-8"))} | {label(f"{d.parent.name}|{d.name}") for d in (ROOT / "commons").glob("*/*/")}
    names = sorted(n for n in names if "?" not in n)
    net, tok = SiglipTextModel.from_pretrained("weights/siglip_base", dtype=KIND, use_safetensors=True).to(DEVICE).eval(), Tokenizer.from_file("weights/siglip_base/tokenizer.json")
    tok.enable_padding(length=64, pad_id=1, pad_token="</s>"); tok.enable_truncation(64)
    v = [net(input_ids=torch.tensor([e.ids for e in tok.encode_batch([p.format(n.replace("|", " ")) for n in names])], device=DEVICE)).pooler_output.float().cpu().numpy()
         for p in ("a photo of a {}.", "a photo of a {} car on a road in India.")]
    np.savez(ROOT / "text.npz", names=np.array(names), vec=np.stack(v)); print(len(names), "labels")


@torch.inference_mode()
def main():
    from transformers import SiglipVisionModel
    cars = commons(commons_boxes()) if sys.argv[1] == "commons" else fgvd()
    if DEVICE == "cuda": torch.cuda.empty_cache()
    net = SiglipVisionModel.from_pretrained("weights/siglip_base", dtype=KIND, use_safetensors=True).to(DEVICE).eval()
    files, names, splits, widths, out, batch, t = [], [], [], [], [], [], time.time()

    def flush():
        x = torch.from_numpy(np.stack(batch)).to(DEVICE, KIND).permute(0, 3, 1, 2) / 127.5 - 1
        r = net(pixel_values=x)
        out.append(torch.cat([r.pooler_output, r.last_hidden_state.mean(1)], 1).float().cpu().numpy().astype(np.float16)); batch.clear()

    for f, name, split, img in cars:
        files.append(f); names.append(name); splits.append(split); widths.append(img.shape[1])
        for s in SIZES: batch.append(cv2.resize(shrink(img, s), (224, 224), interpolation=cv2.INTER_CUBIC)[:, :, ::-1])
        if len(batch) >= 64: flush()
    if batch: flush()
    v = np.concatenate(out).reshape(len(files), len(SIZES), -1)
    np.savez(ROOT / f"{sys.argv[1]}.npz", crop=np.array(files), name=np.array(names), split=np.array(splits), width=np.array(widths), vec=v)
    print(len(files), "cars", v.shape, f"{time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    text() if sys.argv[1] == "text" else main()
