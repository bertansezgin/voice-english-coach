"""Offline stand-ins for the vendor clients (same interface as coach.services)."""
from __future__ import annotations

import asyncio

from coach.services import Services, SttEvent


class FakeSTT:
    """Emits a final transcript once ``after_bytes`` of audio have arrived."""

    def __init__(self, script: list[tuple[int, SttEvent]]):
        self.script = list(script)
        self.received = 0
        self.q: asyncio.Queue = asyncio.Queue()
        self.connected = False

    async def connect(self):
        self.connected = True

    async def send(self, pcm: bytes):
        self.received += len(pcm)
        while self.script and self.received >= self.script[0][0]:
            self.q.put_nowait(self.script.pop(0)[1])

    async def finish(self):
        self.q.put_nowait(None)

    async def events(self):
        while (ev := await self.q.get()) is not None:
            yield ev


class FakeLLM:
    def __init__(self, deltas: list[str]):
        self.deltas = deltas
        self.last_usage = (0, 0)
        self.calls: list[list[dict]] = []
        self.warmed = 0

    async def warm(self):
        self.warmed += 1

    async def stream(self, messages):
        self.calls.append(messages)
        for d in self.deltas:
            await asyncio.sleep(0)
            yield d
        self.last_usage = (100, 20)


class FakeTTS:
    def __init__(self):
        self.texts: list[str] = []
        self.warmed = 0

    async def warm(self):
        self.warmed += 1

    async def stream(self, text: str):
        self.texts.append(text)
        yield b"\x01\x00" * 240  # 10 ms of 24 kHz audio


def fake_services(script, deltas) -> Services:
    return Services(stt=FakeSTT(script), llm=FakeLLM(deltas), tts=FakeTTS())
