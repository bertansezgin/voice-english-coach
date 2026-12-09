"""Thin async clients for the three vendors.

STT: Deepgram live (WebSocket) speech-to-text.
LLM: Groq chat completions (OpenAI-compatible), streamed.
TTS: Deepgram Aura-2 text-to-speech, streamed over HTTP.

Each one has a matching fake in tests/fakes.py with the same interface.
"""
from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import AsyncIterator
from urllib.parse import urlencode

import httpx
import websockets
from openai import AsyncOpenAI

from .config import STT_SAMPLE_RATE, TTS_SAMPLE_RATE, Keys, Profile


@dataclass
class SttEvent:
    kind: str  # "partial" | "final" | "utterance_end"
    text: str = ""
    speech_final: bool = False
    last_word_end: float | None = None  # seconds into the audio stream


class DeepgramSTT:
    def __init__(self, key: str, profile: Profile) -> None:
        params = {
            "model": profile.stt_model,
            "language": "en",
            "encoding": "linear16",
            "sample_rate": STT_SAMPLE_RATE,
            "channels": 1,
            "interim_results": "true",
            "smart_format": "true",
            "endpointing": profile.endpointing_ms,
            "utterance_end_ms": profile.utterance_end_ms,
            "vad_events": "true",
        }
        self._url = "wss://api.deepgram.com/v1/listen?" + urlencode(params)
        self._key = key
        self._ws = None

    async def connect(self) -> None:
        self._ws = await websockets.connect(
            self._url, additional_headers={"Authorization": f"Token {self._key}"}, max_size=None
        )

    async def send(self, pcm: bytes) -> None:
        await self._ws.send(pcm)

    async def finish(self) -> None:
        try:
            await self._ws.send(json.dumps({"type": "CloseStream"}))
        except websockets.ConnectionClosed:
            pass

    async def close(self) -> None:
        if self._ws is not None:
            await self._ws.close()

    async def events(self) -> AsyncIterator[SttEvent]:
        try:
            async for raw in self._ws:
                msg = json.loads(raw)
                if msg.get("type") == "Results":
                    alt = msg["channel"]["alternatives"][0]
                    words = alt.get("words") or []
                    yield SttEvent(
                        kind="final" if msg.get("is_final") else "partial",
                        text=alt.get("transcript", ""),
                        speech_final=bool(msg.get("speech_final")),
                        last_word_end=words[-1]["end"] if words else None,
                    )
                elif msg.get("type") == "UtteranceEnd":
                    yield SttEvent(kind="utterance_end", last_word_end=msg.get("last_word_end"))
        except websockets.ConnectionClosed:
            return


class GroqLLM:
    def __init__(self, key: str, profile: Profile) -> None:
        self._client = AsyncOpenAI(api_key=key, base_url="https://api.groq.com/openai/v1")
        self._profile = profile
        self.last_usage: tuple[int, int] = (0, 0)

    async def warm(self) -> None:
        """Open the HTTPS connection before it is needed (free metadata call)."""
        await self._client.models.list()

    async def close(self) -> None:
        await self._client.close()

    async def stream(self, messages: list[dict]) -> AsyncIterator[str]:
        self.last_usage = (0, 0)
        resp = await self._client.chat.completions.create(
            model=self._profile.llm_model,
            messages=messages,
            stream=True,
            stream_options={"include_usage": True},
            reasoning_effort=self._profile.reasoning_effort,
            max_completion_tokens=1024,
            temperature=0.3,
            extra_body={"include_reasoning": False},
        )
        async for chunk in resp:
            if chunk.usage:
                self.last_usage = (chunk.usage.prompt_tokens, chunk.usage.completion_tokens)
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content


class DeepgramTTS:
    def __init__(self, key: str, profile: Profile) -> None:
        self._client = httpx.AsyncClient(
            timeout=30,
            headers={"Authorization": f"Token {key}"},
            limits=httpx.Limits(keepalive_expiry=60),
        )
        self._params = {
            "model": profile.tts_voice,
            "encoding": "linear16",
            "sample_rate": TTS_SAMPLE_RATE,
            "container": "none",
        }

    async def warm(self) -> None:
        """Open the HTTPS connection before it is needed (free metadata call)."""
        await self._client.get("https://api.deepgram.com/v1/projects")

    async def stream(self, text: str, retries: int = 1) -> AsyncIterator[bytes]:
        """Yield int16 PCM; every chunk has an even number of bytes.

        A 5xx answer (before any audio) is retried ``retries`` times: one
        benchmark run in 260 failed on a single 503 from the TTS endpoint.
        """
        for attempt in range(retries + 1):
            async with self._client.stream(
                "POST", "https://api.deepgram.com/v1/speak", params=self._params, json={"text": text}
            ) as r:
                if r.status_code >= 500 and attempt < retries:
                    continue
                r.raise_for_status()
                async for chunk in self._even(r.aiter_bytes()):
                    yield chunk
                return

    @staticmethod
    async def _even(chunks: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
        carry = b""
        async for chunk in chunks:
            chunk = carry + chunk
            cut = len(chunk) - len(chunk) % 2
            carry = chunk[cut:]
            if cut:
                yield chunk[:cut]

    async def close(self) -> None:
        await self._client.aclose()


@dataclass
class Services:
    stt: object
    llm: object
    tts: object


def make_services(keys: Keys, profile: Profile) -> Services:
    return Services(
        stt=DeepgramSTT(keys.deepgram, profile),
        llm=GroqLLM(keys.groq, profile),
        tts=DeepgramTTS(keys.deepgram, profile),
    )


async def aclose_services(s: Services) -> None:
    for c in (s.stt, s.llm, s.tts):
        close = getattr(c, "close", None)
        if close:
            await close()
