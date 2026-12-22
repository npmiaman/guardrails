"""How well does it work on YOUR cameras? No labels needed: it runs, then asks you about 20 people.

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
    names = {name for pictures in tape.pictures.values() for _, name in pictures}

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
        return {"questions": [{"mark": person(q["mark"]), "options": [person(o) for o in q["options"]]} for q in ask], "answers": answers}

    @app.get("/picture/{name}")
    def picture(name: str):
        if name not in names:
            raise HTTPException(404)
        return FileResponse(out / "pictures" / name, media_type="image/jpeg")

    @app.post("/answer/{n}")
    async def answer(n: int, request: Request):
        picked = await request.json()
        if not 0 <= n < len(ask) or not (picked is None or isinstance(picked, list) and all(type(i) is int and 0 <= i < len(ask[n]["options"]) for i in picked)):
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
    info, w = tape.info, footage.warnings_of(tape)
    lines = [f"{info['seconds']:.0f} s of film, {len(info['cameras'])} cameras, {w['long_tracks']} people tracks of 2 s or longer", ""]
    for c in info["cameras"]:
        share = f"{c['big'] / c['people']:.0%} big enough to recognise" if c["people"] else "nobody seen"
        size = '{} x {}'.format(*c['size']) if c['size'] else 'no picture'
        lines.append(f"{c['id']}: {size}, {c['length']:.0f} s, {'mapped' if c['mapped'] else 'not mapped'}, {share}")
    if len({round(c["length"]) for c in info["cameras"]}) > 1:
        lines.append("The videos differ in length. Did they start at the same moment? See delay_s in specs/system.md")
    lines += ["", f"People whose number broke in two: {w['broken']:.0%} of tracks"]
    if w["apart_m"] is not None:
        lines.append(f"Mapped cameras put the same person {w['apart_m']:.1f} m apart (half of the {w['shared_numbers']} shared numbers are better). Over 1.5 m: check the map points and the timing")
    if info["faults"]:
        lines.append(f"PROBLEMS while running: {info['faults']}")
    if r and r["answered"]:
        lines += ["", f"Your answers: {r['answered']} of {r['people']} people"]
        for name, text in (("followed", "Followed by itself, right"), ("number", "Same number in two mapped cameras, right"), ("asked", "Asked you, and it was them"),
                           ("found_or_asked", "Seen again, and it noticed or asked, AT BEST")):
            v = r[name]
            if v["of"]:
                span = f"; most likely between {v['range'][0]:.0%} and {v['range'][1]:.0%}, from {v['people']} people" if name != "found_or_asked" else "; you only saw 8 pictures a person, so the real share is lower"
                lines.append(f"  {text}: {v['right']} of {v['of']} ({v['share']:.0%}{span})")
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
        ask = footage.questions(tape, a.people)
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
        raise SystemExit("\nNobody was in view for 2 s or longer, so there is nothing to ask.")
    import uvicorn
    print(f"\nNow answer the questions at http://127.0.0.1:{a.port}  (Ctrl+C to stop)", flush=True)
    threading.Timer(1.5, webbrowser.open, [f"http://127.0.0.1:{a.port}"]).start()
    uvicorn.run(make_app(out, ask, tape), host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
