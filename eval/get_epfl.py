"""Fetch two small sites with four cameras in step and labels, for eval/prove_footage.py (about 630 MB): a lab and a terrace.
From EPFL CVLab, for research only: https://www.epfl.ch/labs/cvlab/data/data-pom-index-php/ (cite Fleuret et al., "Multi-Camera
People Tracking with a Probabilistic Occupancy Map", PAMI 2008). Never commit it. Every file is checked against a known SHA-256.
usage: python -I eval/get_epfl.py    makes data/epfl/. A second run fetches only what is missing."""
import hashlib, shutil, subprocess, sys, zipfile
from pathlib import Path
TEXT, FILM = "https://www.epfl.ch/labs/cvlab/wp-content/uploads/2018/08/", "https://documents.epfl.ch/groups/c/cv/cvlab-pom-video{}/www/"
FILES = {
    TEXT + "calibration-6p.txt": "999ce35ba279dc396ace18cbfd39cc49a490e77fc3b3dcb4fb24ef3fc66a919c",
    TEXT + "gt_lab_6p.txt": "c68c518f27fff7131b41ba5e0a597b0255a6362edfcb31e4cba28e942a882733",
    TEXT + "gt_terrace1.txt": "01cdab1de827dc25ffd4ae3f0d71bc947c8a4b11b6248f1ce562b08e8b45df2d",
    TEXT + "terrace-tsai.zip": "bf306eb253552be81f785d61d3d2e57e8331acc04d65076a47e623ea2eb83d56",
    FILM.format(1) + "6p-c0.avi": "0ea883222b6518a321d081b2e5570c0b02d568b5cc7cb70b6b72d4af8d50d8a9",
    FILM.format(1) + "6p-c1.avi": "17e497340d92291793649dd378923c717eb2f7a0a419419041d9d9415f8b534f",
    FILM.format(1) + "6p-c2.avi": "5c1a2a33b9530ef5af998f2822917b3719be10afd94c41b31fe6925619e001ec",
    FILM.format(1) + "6p-c3.avi": "8a30b55b574a39117977579bd952a019bccbc6d4ec2e04e06bf7ecefcfc5d45f",
    FILM.format(3) + "terrace1-c0.avi": "b7efa4d87e9080baecbf52e0fce5a6c014e14dcfe3b1089c14f9008194bcc106",
    FILM.format(3) + "terrace1-c1.avi": "5f92cb6046576c83210cbeccfd3953a6423e7e04b2b5cd31f179d2e78d111400",
    FILM.format(3) + "terrace1-c2.avi": "0bd0db14c4e4a92b2549322f1d0eabd6109851b0db6a0a9c131db81e2be0559a",
    FILM.format(3) + "terrace1-c3.avi": "cfab23df335ef643c24a9bb42d6b01d7b6184589f2b8b627d3a2e9c2717dc496",
}
out = Path("data/epfl"); out.mkdir(parents=True, exist_ok=True)


def good(path, sha):
    if not path.exists(): return False
    with path.open("rb") as f: return hashlib.file_digest(f, "sha256").hexdigest() == sha


for url, sha in FILES.items():
    path = out / url.rsplit("/", 1)[1]
    if good(path, sha): continue
    if shutil.disk_usage(out).free < 3e9: sys.exit("less than 3 GB free, stopping")
    part = path.with_name(path.name + ".part")
    subprocess.run(["curl", "-sfL", "--retry", "5", "--max-filesize", "250000000", "-o", part, url], check=True)
    if not good(part, sha):
        part.unlink(); sys.exit(f"{path.name}: not the file this script was written for, deleted")
    part.replace(path); print(path.name, flush=True)
with zipfile.ZipFile(out / "terrace-tsai.zip") as z:
    for c in range(4):
        name = next(n for n in z.namelist() if n.rsplit("/", 1)[-1] == f"terrace-tsai-c{c}.xml")
        (out / f"terrace-tsai-c{c}.xml").write_bytes(z.read(name))      # by our own name, whatever path the zip gives
