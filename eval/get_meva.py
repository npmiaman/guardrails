"""Fetch 85 s from 4 synchronised MEVA cameras (downloads about 0.7 GB): a bus stop, a road, car parks and a drive, 2018-03-07.
RESERVED AS AN UNSEEN TEST, see specs/evaluation.md: tune nothing on it, and do not open it in server.py or run the
detector on it before that test. Every download is checked against a known SHA-256 and nothing in it is executed.
Licence CC BY 4.0, credit in cameras.json. A second run fetches only what is missing.
usage: python -I eval/get_meva.py    makes data/meva/cameras.json and one .mp4 per camera"""
import hashlib, json, math, re, shutil, subprocess, sys
from pathlib import Path
import cv2, numpy as np
S3 = "https://mevadata-public-01.s3.amazonaws.com/"
REPO = "https://gitlab.kitware.com/meva/meva-data-repo/-/raw/421841a75577b697c314e952e585aecbb1b99e17/"   # refuses browser-like User-Agents
LAT, LON, K_DEG = 39.04977294, -85.52924953, 6_371_000 * math.pi / 180      # origin of the camera models; as in guardrails/site.py
START, SECONDS, FPS = 55, 85, 30          # the cut: 17:00:55 to 17:02:20
# clip and its SHA-256, camera model and its SHA-256. The first camera is the origin of the metres.
CAMS = {
    "G436": ("2018-03-07.17-00-01.17-05-01.hospital", "3ee6a22f3624f2605ec41814793482497f216817acab4bec0492c09a10a33909",
             "2018-03-05.18-10-00.18-15-00.hospital", "2dd4addfd412bf8b46dd30b47203d47182dc9ea14dda97f29838fcd659197088"),
    "G341": ("2018-03-07.17-00-05.17-05-05.hospital", "d758bc2a5c50ea5c11b4556543ea3a972e54b0348c008faea0f8ea936884d625",
             "2018-03-05.15-55-00.16-00-00.hospital", "94dbba22aaf17d977f19acc341cb3a7633c6ab7b5a3c57f1ddc073d8b3b6db47"),
    "G424": ("2018-03-07.17-00-06.17-05-06.school", "a8602d4c158bde0c6155030d54da24ed2711a44b4c9ede4f5ae396de5d4a2d91",
             "2018-03-05.18-25-00.18-29-31.school", "1875b40cc3a3467424fbd5e464b75781116f5e88484424762643c4ecd0473a71"),
    "G336": ("2018-03-07.17-00-06.17-05-00.school", "864a70daa5a12906a444209ea07cf5dcf1f46a5dfc166f45f0da3a60a1468fc0",
             "2018-03-06.15-05-02.15-10-02.school", "8ebf752e92909253c3d147f810245997d66b76c1c61b93045d307a9e3db56228"),
}
LICENCE = "bdeedfb765049c87f92a2450369ad70882fca3371190b2a6b7e560e103c922e8"
GROUND = "8ea05cec10190708c32cc99a3d5b4cfe923bf9b29c85bc65f6fca5a8d9cad454"
# Only these get a homography. G336 zooms in and out by up to 13% during the slot. G424 is right to 0.5 m within
# 60 m, but 2 to 7 m wrong at 130 m, where it overlaps G436. Checked against the site's aerial photo.
CALIBRATED = {"G436", "G341"}
out = Path("data/meva"); (out / "meta").mkdir(parents=True, exist_ok=True)


def good(path, sha):
    if not path.exists(): return False
    with path.open("rb") as f: return hashlib.file_digest(f, "sha256").hexdigest() == sha


def get(url, path, sha):
    if good(path, sha): return path
    if shutil.disk_usage(out).free < 3e9: sys.exit("less than 3 GB free, stopping")
    part = path.with_name(path.name + ".part")
    if not good(part, sha):                      # a download that stopped carries on from where it was
        subprocess.run(["curl", "-sfL", "--retry", "10", "--retry-all-errors", "--max-filesize", "250000000", "-C", "-", "-o", part, url], check=True)
        if not good(part, sha):
            part.unlink()                        # or the next run would try to carry on from it
            raise RuntimeError(f"{path.name}: not the file this script was written for, deleted")
    return part.replace(path)


def homography(cam, model, ground):
    """Camera model + the site's 3D ground -> best flat mapping from pixels to metres within 120 m of the camera."""
    v = np.array(model.read_text().split(), float)
    K, R, T, D = v[:9].reshape(3, 3), v[9:18].reshape(3, 3), v[18:21], np.append(v[21:], [0] * 5)[:5]
    q = ground @ R.T + T
    near = (q[:, 2] > 2) & (np.linalg.norm(q, axis=1) < 120)
    near[near] = (np.abs(q[near, :2] / q[near, 2:]) < [1104 / K[0, 0], 621 / K[1, 1]]).all(1)   # the lens formula folds back outside the view
    g = ground[near]
    px = cv2.projectPoints(g, cv2.Rodrigues(R)[0], T, K, D)[0][:, 0]
    seen = ((px >= 0) & (px < [1920, 1080])).all(1)
    px, g = px[seen], g[seen, :2]
    H = cv2.findHomography(px, g)[0]
    e = np.linalg.norm(cv2.perspectiveTransform(px[None], H)[0] - g, axis=1)
    print(f"{cam}: flat-ground error median {np.median(e):.2f} m, 95% under {np.percentile(e, 95):.2f} m")
    return H, -R.T @ T


get("https://mevadata.org/resources/MEVA-data-license.txt", out / "LICENSE.txt", LICENCE)
for cam, (clip, sha, model, model_sha) in CAMS.items():
    name = f"{clip}.{cam}"
    get(f"{REPO}metadata/camera-models/krtd/{model}.{cam}.krtd", out / "meta" / f"{cam}.krtd", model_sha)
    # clips start a few seconds apart: the name says when, to the second, so cameras are in step to about 0.5 s
    late = int(re.match(r"[\d-]+\.17-00-(\d\d)", clip)[1])
    if not (out / f"{cam}.mp4").exists():        # once cut, the 5-minute .avi can be deleted and is not fetched again
        get(f"{S3}drops-123-r13/2018-03-07/17/{name}.r13.avi", out / f"{name}.r13.avi", sha)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-threads", "2", "-ss", str(START - late), "-i", out / f"{name}.r13.avi",
                        "-frames:v", str(SECONDS * FPS), "-an", "-c:v", "libx264", "-threads", "2", "-preset", "fast", "-crf", "23",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-f", "mp4", out / f"{cam}.part"], check=True)
        (out / f"{cam}.part").replace(out / f"{cam}.mp4")
if not (out / "cameras.json").exists():
    ply = get(f"{S3}mutc-3d-model/model_segmentations/coarse/background.ply", out / "meta/ground.ply", GROUND)
    b = ply.read_bytes(); start = b.index(b"end_header") + 11
    v = np.frombuffer(b, np.dtype([("p", "<f4", 3), ("rgb", "u1", 3), ("n", "<f4", 3), ("density", "<f4")]),
                      int(re.search(rb"element vertex (\d+)", b)[1]), start)
    ground = v["p"][v["n"][:, 2] > .8].astype(float)
    ply.unlink()
    fits = {cam: homography(cam, out / "meta" / f"{cam}.krtd", ground) for cam in CAMS}
    e0, n0, _ = next(iter(fits.values()))[1]       # the project's origin is the first camera
    cams = []
    for cam, (H, (e, n, _)) in fits.items():
        H = np.array([[1, 0, -e0], [0, 1, -n0], [0, 0, 1]]) @ H
        cams.append({"id": cam, "lat": round(LAT + n / K_DEG, 7), "lon": round(LON + e / K_DEG / math.cos(math.radians(LAT)), 7),
                     "source": f"{cam}.mp4", **({"homography": (H / H[2, 2]).tolist()} if cam in CALIBRATED else {})})
    note = ('"Multiview Extended Video with Activities" (MEVA) dataset by Kitware Inc. and the Intelligence Advanced Research '
            "Projects Activity (IARPA), CC BY 4.0, https://creativecommons.org/licenses/by/4.0/. Cut and re-encoded.")
    (out / "cameras.json").write_text(json.dumps({"_note": note, "neighbours": 3, "max_link_m": 400, "cameras": cams}, indent=1))
