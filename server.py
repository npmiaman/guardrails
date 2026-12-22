"""Operator dashboard.  .venv/bin/python server.py demo/cameras.json  ->  http://127.0.0.1:8000

Local only by design: there is no login yet, so it refuses to start on any other address.
"""
import argparse
import threading
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

PAGE = Path(__file__).parent / "static"
HOSTS = ["127.0.0.1", "localhost"]      # the only names the page answers to, and the only ones it may be started on


def make_app(engine):
    app = FastAPI()
    app.mount("/static", StaticFiles(directory=PAGE))
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=HOSTS)

    @app.middleware("http")
    async def own_page_only(request, call_next):
        """Another website open in the operator's browser must not be able to press these buttons."""
        origin = request.headers.get("origin")
        if request.method == "POST" and origin not in (None, f"http://{request.headers.get('host')}"):
            return JSONResponse({"detail": "wrong origin"}, 403)
        return await call_next(request)

    @app.exception_handler(KeyError)
    async def gone(request, error):
        return JSONResponse({"detail": "no longer there"}, 404)

    @app.get("/")
    def index():
        return FileResponse(PAGE / "index.html")

    @app.get("/state")
    def state():
        return engine.state()

    @app.get("/view/{cam}")
    def view(cam: str):
        picture = engine.cameras[cam].picture() if cam in engine.cameras else None
        if not picture:
            raise HTTPException(404)
        return Response(picture, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/crop/{cam}/{track}")
    def crop(cam: str, track: int):
        if (cam, track) not in engine.crops:
            raise HTTPException(404)
        return Response(engine.crops[cam, track], media_type="image/jpeg")

    @app.post("/mark/{cam}")
    def mark(cam: str, x: float, y: float):
        if cam not in engine.cameras:
            raise HTTPException(404)
        case = engine.mark(cam, x, y)
        return {"case": case.id if case else None}

    @app.post("/alerts/{alert_id}")
    def alert(alert_id: int, confirm: bool):
        engine.resolve_alert(alert_id, confirm)
        return {}

    @app.post("/cases/{case_id}/judge")
    def judge(case_id: int, cam: str, track: int, same: bool):
        try:
            engine.judge(case_id, cam, track, same)
        except KeyError:
            raise HTTPException(409, "that sighting is no longer a candidate")
        return {}

    @app.post("/cases/{case_id}/close")
    def close(case_id: int):
        engine.close(case_id)
        return {}

    @app.post("/errors/acknowledge")
    def acknowledge():
        engine.acknowledge()
        return {}

    return app


def main():
    p = argparse.ArgumentParser(description="Operator dashboard")
    p.add_argument("config", nargs="?", default="demo/cameras.json")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()
    if a.host not in HOSTS:
        p.error(f"refusing to listen on {a.host}, only on {' or '.join(HOSTS)}: there is no login, so anyone who can reach this port could follow people. "
                "Use the machine itself, or see 'Remote access' in specs/system.md")
    from guardrails.engine import Engine
    engine = Engine(a.config)
    engine.detector.load(), engine.embed.load()         # a missing model must stop the start, not the tracking
    work = threading.Thread(target=engine.run, daemon=True); work.start()
    uvicorn.run(make_app(engine), host=a.host, port=a.port, log_level="warning")
    engine.stopping.set(); work.join(10)        # let the last step finish, or its half-done work is logged as a fault


if __name__ == "__main__":
    main()
