"""FastAPI app: static page at /, audio WebSocket at /ws?profile=improved."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import PROFILES, load_keys
from .metrics import Usage, cost_per_minute
from .pipeline import CoachSession
from .services import aclose_services, make_services

STATIC = Path(__file__).resolve().parent.parent / "static"

app = FastAPI(title="Voice English Coach")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
# Tests replace this with a factory that returns fakes.
app.state.make_services = lambda profile: make_services(load_keys(), profile)


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket, profile: str = "improved") -> None:
    await ws.accept()
    if profile not in PROFILES:
        await ws.send_json({"type": "error", "message": f"unknown profile {profile}"})
        await ws.close()
        return
    prof = PROFILES[profile]
    services = app.state.make_services(prof)
    lock = asyncio.Lock()
    open_ = True

    async def send_json(obj: dict) -> None:
        if open_:
            async with lock:
                await ws.send_text(json.dumps(obj))

    async def send_bytes(b: bytes) -> None:
        if open_:
            async with lock:
                await ws.send_bytes(b)

    session = CoachSession(services, prof, send_json, send_bytes)
    await session.start()
    await send_json({"type": "ready", "profile": prof.name})
    started = asyncio.get_running_loop().time()
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                open_ = False
                break
            if msg.get("bytes"):
                await session.feed_audio(msg["bytes"])
            elif msg.get("text") and json.loads(msg["text"]).get("type") == "stop":
                break
    except WebSocketDisconnect:
        open_ = False
    summary = await session.close()
    elapsed = asyncio.get_running_loop().time() - started
    u = Usage(summary["stt_seconds"], summary["llm_in"], summary["llm_out"], summary["tts_chars"])
    if summary["stt_seconds"] > 0:
        summary["cost_per_min_usd"] = cost_per_minute(u, prof.llm_model, summary["stt_seconds"])
    summary["wall_seconds"] = round(elapsed, 3)
    await aclose_services(services)
    if open_:
        await send_json({"type": "session_end", "summary": summary})
        await ws.close()
