import sys
import threading
import time

import numpy as np
import pytest
import uvicorn
from fastapi.testclient import TestClient

from helpers import engine, run
from server import HOSTS, main, make_app

PERSON = ("person", .9, (100, 100, 200, 400))
HOSTILE = """a'"><img src=x onerror=alert(1)>"""


@pytest.fixture
def e(tmp_path):
    e = engine(tmp_path, ["A", "B"], see=[PERSON])
    run(e, 4)
    return e


@pytest.fixture
def web(e):
    return TestClient(make_app(e), base_url="http://127.0.0.1:8000", raise_server_exceptions=False)


def test_operator_actions(e, web):
    assert web.post("/mark/A?x=.12&y=.35").json() == {"case": 1}
    assert web.post("/mark/A?x=.9&y=.9").json() == {"case": None}
    assert [c["id"] for c in web.get("/state").json()["cases"]] == [1]
    assert web.get("/view/A").headers["content-type"] == web.get("/crop/A/1").headers["content-type"] == "image/jpeg"
    assert web.post("/cases/1/judge?cam=B&track=99&same=true").status_code == 409
    e._alert(e.cameras["A"], 1, "stopped")
    assert web.post("/alerts/1?confirm=false").status_code == 200 and not e.alerts
    e._fault("A", ValueError("x"))
    assert web.post("/errors/acknowledge").status_code == 200 and not web.get("/state").json()["faults"]
    assert web.post("/cases/1/close").status_code == 200 and e.mesh.cases[1].status == "closed"
    for gone in ("/mark/Z?x=0&y=0", "/alerts/7?confirm=true", "/cases/9/close"):
        assert web.post(gone).status_code == 404
    assert web.get("/view/Z").status_code == web.get("/crop/A/99").status_code == 404


def test_other_websites_cannot_press_the_buttons(e, web):
    assert web.post("/mark/A?x=.12&y=.35", headers={"origin": "http://evil.example"}).status_code == 403
    assert web.get("/state", headers={"host": "evil.example"}).status_code == 400
    assert not e.mesh.cases
    assert web.post("/mark/A?x=.12&y=.35", headers={"origin": "http://127.0.0.1:8000"}).status_code == 200


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.5", "::", "example.com", "::1", "127.0.0.2"])
def test_refuses_to_listen_where_it_would_not_answer(host, monkeypatch, capsys):
    """Other machines, but also ::1 and 127.0.0.2: it used to start there and then turn every request away."""
    monkeypatch.setattr(sys, "argv", ["server.py", "--host", host])
    with pytest.raises(SystemExit):
        main()
    assert "there is no login" in capsys.readouterr().err


@pytest.mark.parametrize("host", HOSTS)
def test_answers_wherever_it_may_be_started(host, tmp_path):
    assert TestClient(make_app(engine(tmp_path)), base_url=f"http://{host}:8000").get("/state").status_code == 200


def test_page_in_a_browser(tmp_path):
    """The real page in Chrome on a scripted engine: hostile names stay text, and every button works."""
    sync = pytest.importorskip("playwright.sync_api")
    looks = {"now": 0}
    e = engine(tmp_path, [{"id": HOSTILE, "rules": [{"type": "restricted_zone", "name": HOSTILE, "zone": [[0, 0], [1, 0], [1, 1], [0, 1]]}]}, "B"],
               see=[PERSON], look=lambda kind, crops: [np.array([.66, .7513]) if looks["now"] else np.array([1., 0]) for _ in crops])
    e.cameras["B"].read = lambda t: None
    run(e, 4)
    server = uvicorn.Server(uvicorn.Config(make_app(e), host="127.0.0.1", port=0, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(.05)
    port = server.servers[0].sockets[0].getsockname()[1]
    with sync.sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="chrome")
        except sync.Error as error:
            pytest.skip(f"no Chrome: {error}")
        page, problems, asked = browser.new_page(), [], []
        page.on("pageerror", lambda x: problems.append(str(x)))
        page.on("dialog", lambda d: (problems.append("script ran: " + d.message), d.dismiss()))
        page.on("request", lambda r: asked.append(r.url))
        until = lambda ok: page.wait_for_function(ok, timeout=8000)
        page.goto(f"http://127.0.0.1:{port}")
        page.get_by_role("button", name="Confirm and follow").wait_for()
        assert HOSTILE in page.locator("#alerts").inner_text() and HOSTILE in page.locator("#cams").inner_text()
        assert page.locator("img[src=x]").count() == 0
        page.get_by_role("button", name="Confirm and follow").click()
        page.get_by_role("button", name="Close").wait_for()
        # they turn up in the other camera, looking too different for the system to decide alone
        looks["now"] = 1
        e.cameras[HOSTILE].read, e.cameras["B"].read = lambda t: None, lambda t: np.zeros((720, 1280, 3), np.uint8)
        e.t, e.mesh.start = 70.0, -600
        run(e, 4)
        assert len(e.mesh.cases[1].trail) == 1 and e.mesh.suggestions(e.mesh.cases[1])
        page.get_by_role("button", name="Yes").click()
        page.get_by_role("button", name="Wrong").click()
        until("!document.querySelector('#cases').innerText.includes('Wrong')")
        assert len(e.mesh.cases[1].trail) == 1
        e._fault("B", ValueError(HOSTILE))
        page.get_by_role("button", name="Seen it").click()
        until("!document.querySelector('#faults').innerText")
        page.get_by_role("button", name="Close").click()
        until("document.querySelector('#cases').innerText.includes('closed')")
        assert not problems and all(u.startswith((f"http://127.0.0.1:{port}/", "data:")) for u in asked), (problems, asked)
        browser.close()
    server.should_exit = True
