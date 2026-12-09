import json

from fastapi.testclient import TestClient

from coach.server import app
from coach.services import SttEvent

from .fakes import fake_services


def test_websocket_round_trip():
    final = SttEvent(kind="final", text="She don't like coffee", speech_final=True, last_word_end=0.5)
    app.state.make_services = lambda p: fake_services([(32_000, final)], ['Small fix: "She doesn\'t like coffee." ', "Why not?"])
    client = TestClient(app)
    with client.websocket_connect("/ws?profile=improved") as ws:
        assert json.loads(ws.receive_text())["type"] == "ready"
        for _ in range(60):
            ws.send_bytes(b"\x00" * 640)
        got_audio, types = False, []
        while "turn_end" not in types:
            msg = ws.receive()
            if msg.get("bytes"):
                got_audio = True
            else:
                types.append(json.loads(msg["text"])["type"])
        ws.send_text(json.dumps({"type": "stop"}))
        while True:
            m = json.loads(ws.receive_text())
            if m["type"] == "session_end":
                break
    assert got_audio
    assert "turn_start" in types
    assert m["summary"]["turns"][0]["coach_text"].startswith("Small fix")
    assert m["summary"]["cost_per_min_usd"]["total"] > 0


def test_unknown_profile_is_rejected():
    client = TestClient(app)
    with client.websocket_connect("/ws?profile=nope") as ws:
        assert json.loads(ws.receive_text())["type"] == "error"


def test_index_served():
    r = TestClient(app).get("/")
    assert r.status_code == 200 and "Voice English Coach" in r.text
