"""How look similarity becomes evidence, per kind: log likelihood ratio = slope * similarity + offset.

calibration.json is the only copy. The engine reads it, and the scripts that measure it write it when asked to."""
import json
import subprocess
from pathlib import Path

FILE, KINDS = Path(__file__).with_name("calibration.json"), ("person", "vehicle")


def load(file=FILE):
    data = json.loads(Path(file).read_text(encoding="utf-8"))
    missing = [k for k in KINDS if k not in data]
    if missing:
        raise ValueError(f"{file}: no calibration for {', '.join(missing)}")
    return {k: (float(data[k]["slope"]), float(data[k]["offset"])) for k in KINDS}


def save(kind, slope, offset, source, file=FILE):
    """Replace one kind and leave the others alone. `source`: the data and script behind the numbers."""
    data = json.loads(Path(file).read_text(encoding="utf-8")) if Path(file).exists() else {}
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=FILE.parent).stdout.strip()
    data[kind] = {"slope": float(slope), "offset": float(offset), "source": source, "commit": commit or "unknown"}
    Path(file).write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
