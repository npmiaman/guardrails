"""How well does it work on YOUR cameras? No labels needed: it runs, then asks you about 20 people and 10 vehicles.

    python check_footage.py C:/my_videos            a folder with one video per camera, recorded at the same time
    python check_footage.py C:/site/cameras.json    or a site that is already set up

Add --seconds 60 for a quick try, --people 40 for a surer score. Answers are kept, so you can stop and go on later.
Everything stays on this computer. The results folder holds pictures of people: delete it when you are done.
"""
import argparse
import json
import threading
import webbrowser
from pathlib import Path

from guardrails import footage


def make_app(out, ask, tape):
    """The page with the questions. It does not say what the system thought."""
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import FileResponse, JSONResponse
    from starlette.middleware.trustedhost import TrustedHostMiddleware
    app, saved, lock = FastAPI(), out / "answers.json", threading.Lock()
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    answers = json.loads(saved.read_text()) if saved.exists() else {}
    names = {name for pictures in tape.pictures.values() for _, name in pictures} | {name for *_, name in tape.info.get("stills", ())}

    @app.middleware("http")
    async def own_page_only(request, call_next):
        if request.method == "POST" and request.headers.get("origin") not in (None, f"http://{request.headers.get('host')}"):
            return JSONResponse({"detail": "wrong origin"}, 403)
        return await call_next(request)

    def person(key):
        k = tape.tracks[tuple(key)]
        return {"cam": key[0], "first": round(k["first"]), "last": round(k["last"]), "pictures": [n for _, n in tape.pictures[tuple(key)]]}

    @app.get("/")
    def page():
        return FileResponse(Path(__file__).parent / "static" / "check.html")

    @app.get("/questions")
    def questions():
        return {"questions": [shown(q) for q in ask], "answers": answers}

    def shown(q):
        if q.get("type") == "one":
            return {"type": "one", "kind": q["kind"], "track": person(q["track"])}
        if q.get("type") == "missed":
            return {k: q[k] for k in ("type", "cam", "t", "picture", "size", "boxes")}
        return {"kind": q.get("kind", "person"), "mark": person(q["mark"]), "options": [person(o) for o in q["options"]]}

    def sensible(q, a):
        if a is None:
            return True
        if not isinstance(a, list) or len(a) > 500:
            return False
        if q.get("type") == "missed":
            place = lambda x: len(x) == 3 and all(type(v) in (int, float) and 0 <= v <= 1 for v in x[:2]) and x[2] in ("person", "vehicle")
            box = lambda x: len(x) == 2 and x[0] == "box" and type(x[1]) is int and 0 <= x[1] < len(q["boxes"])
            return all(isinstance(x, list) and (place(x) or box(x)) for x in a)
        most = len(tape.pictures[tuple(q["track"])]) if q.get("type") == "one" else len(q["options"])
        return all(type(i) is int and 0 <= i < most for i in a)

    @app.get("/picture/{name}")
    def picture(name: str):
        if name not in names:
            raise HTTPException(404)
        return FileResponse(out / "pictures" / name, media_type="image/jpeg")

    @app.post("/answer/{n}")
    async def answer(n: int, request: Request):
        picked = await request.json()
        if not 0 <= n < len(ask) or not sensible(ask[n], picked):
            raise HTTPException(422)
        with lock:
            answers[str(n)] = picked
            saved.write_text(json.dumps(answers))
        return {}

    @app.get("/result")
    def result():
        r = footage.result(ask, answers)
        return {**r, "verdict": footage.verdict(r, tape.info), "text": report(tape, r)}
    return app


def report(tape, r=None):
    info, w, cars = tape.info, footage.warnings_of(tape), footage.warnings_of(tape, "vehicle")
    lines = [f"{info['seconds']:.0f} s of film, {len(info['cameras'])} cameras, {w['long_tracks']} people tracks and {cars['long_tracks']} vehicle tracks of 2 s or longer", ""]
    for c in info["cameras"]:
        share = f"{c['big'] / c['people']:.0%} of people big enough to recognise" if c["people"] else "nobody seen"
        if c.get("vehicles"):
            share += f", {c['big_vehicles'] / c['vehicles']:.0%} of vehicles"
        size = '{} x {}'.format(*c['size']) if c['size'] else 'no picture'
        lines.append(f"{c['id']}: {size}, {c['length']:.0f} s, {'mapped' if c['mapped'] else 'not mapped'}, {share}")
    if len({round(c["length"]) for c in info["cameras"]}) > 1:
        lines.append("The videos differ in length. Did they start at the same moment? See delay_s in specs/system.md")
    lines += ["", f"People whose number broke in two: {w['broken']:.0%} of tracks"]
    if cars["people_tracks"]:
        lines.append(f"Vehicles whose number broke in two: {cars['broken']:.0%} of tracks")
    if w["apart_m"] is not None:
        lines.append(f"Mapped cameras put the same person {w['apart_m']:.1f} m apart (half of the {w['shared_numbers']} shared numbers are better). Over 1.5 m: check the map points and the timing")
    if info["faults"]:
        lines.append(f"PROBLEMS while running: {info['faults']}")
    if not r or not r["all"][0]:
        return "\n".join(lines)
    lines += ["", f"Your answers: {r['all'][0]} of {r['all'][1]}"]
    for r_, what, clear in ((r, "people", "person"), (r["vehicle"], "vehicles", "vehicle")):
        if not r_["answered"]:
            continue
        lines += ["", f"{what.capitalize()} ({r_['answered']} checked)"]
        for name, text in (("followed", "Followed by itself, right"), ("number", "Same number in two mapped cameras, right"), ("asked", "Asked you, and it was the right one"),
                           ("found_or_asked", "Seen again, and it noticed or asked, AT BEST")):
            v = r_[name]
            if v["of"]:
                span = f"; most likely between {v['range'][0]:.0%} and {v['range'][1]:.0%}, from {v['people']} {what}" if name != "found_or_asked" else f"; you only saw 8 pictures a {clear}, so the real share is lower"
                lines.append(f"  {text}: {v['right']} of {v['of']} ({v['share']:.0%}{span})")
    lines.append("")
    for kind, v in r["one"].items():
        if v["of"]:
            lines.append(f"  One number stayed on one {kind}: {v['right']} of {v['of']} ({v['share']:.0%}; most likely between {v['range'][0]:.0%} and {v['range'][1]:.0%})")
    for kind, v in r["missed"].items():
        if v["of"]:
            lines.append(f"  {'People' if kind == 'person' else 'Vehicles'} it found in whole pictures: {v['found']} of {v['of']} ({v['share']:.0%}, {v['pictures']} pictures), and {v['wrong']} wrong or double boxes")
    lines += ["", *footage.verdict(r, info)]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("footage", help="folder with videos, or a cameras.json")
    p.add_argument("--seconds", type=float, help="only the first part of the film")
    p.add_argument("--people", type=int, default=20)
    p.add_argument("--out", help="results folder, default: 'check' beside the videos")
    p.add_argument("--again", action="store_true", help="run the system again; also throws away the answers")
    p.add_argument("--port", type=int, default=8020)
    p.add_argument("--no-page", action="store_true", help="only the report")
    a = p.parse_args()
    config = footage.config_for(a.footage)
    out = Path(a.out) if a.out else config.parent / "check"
    tape_file, ask_file = out / "tape.npz", out / "questions.json"
    if a.again or not tape_file.exists():
        print("Running the system over your film. This takes about as long as the film.")
        tape = footage.record(config, out, a.seconds)
        ask = footage.everything(tape, a.people)
        ask_file.write_text(json.dumps(ask))
        (out / "answers.json").unlink(missing_ok=True)      # they belonged to the questions before
    else:
        print(f"Using the run saved in {out}. Add --again to run the system again.")
        tape, ask = footage.Tape.load(tape_file), json.loads(ask_file.read_text())
    answers = json.loads((out / "answers.json").read_text()) if (out / "answers.json").exists() else {}
    text = report(tape, footage.result(ask, answers))
    (out / "report.txt").write_text(text, encoding="utf-8")
    print("\n" + text)
    if a.no_page:
        return
    if not ask:
        raise SystemExit("\nNobody and nothing was in view for 2 s or longer, so there is nothing to ask.")
    import uvicorn
    print(f"\nNow answer the questions at http://127.0.0.1:{a.port}  (Ctrl+C to stop)", flush=True)
    threading.Timer(1.5, webbrowser.open, [f"http://127.0.0.1:{a.port}"]).start()
    uvicorn.run(make_app(out, ask, tape), host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
