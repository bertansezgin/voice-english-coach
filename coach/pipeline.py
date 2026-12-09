"""One conversation: mic audio in -> STT -> turn detection -> LLM -> TTS -> audio out.

Timing is taken on the server with a monotonic clock. "Speech end" is the wall
time at which the server received the audio containing the learner's last word
(Deepgram gives the word's end time on the audio timeline; we map it back to the
arrival time of that audio). Voice-to-voice latency = first coach audio byte sent
minus speech end.
"""
from __future__ import annotations

import asyncio
import bisect
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from .config import STT_SAMPLE_RATE, TTS_SAMPLE_RATE, Profile
from .metrics import Usage
from .prompts import SYSTEM_PROMPT
from .text import SentenceChunker

SendJson = Callable[[dict], Awaitable[None]]
SendBytes = Callable[[bytes], Awaitable[None]]


@dataclass
class Turn:
    user_text: str
    speech_end: float
    detected: float
    llm_first_token: float | None = None
    llm_done: float | None = None
    first_tts_request: float | None = None
    first_audio: float | None = None
    audio_done: float | None = None
    coach_text: str = ""
    audio_bytes: int = 0
    usage: Usage = field(default_factory=Usage)

    def metrics(self) -> dict:
        def ms(a, b):
            return None if a is None or b is None else round((b - a) * 1000, 1)

        return {
            "user_text": self.user_text,
            "coach_text": self.coach_text,
            "stt_wait_ms": ms(self.speech_end, self.detected),
            "llm_ttft_ms": ms(self.detected, self.llm_first_token),
            "llm_total_ms": ms(self.detected, self.llm_done),
            "tts_ttfb_ms": ms(self.first_tts_request, self.first_audio),
            "voice_to_voice_ms": ms(self.speech_end, self.first_audio),
            "coach_audio_s": round(self.audio_bytes / 2 / TTS_SAMPLE_RATE, 3),
            "llm_in": self.usage.llm_in,
            "llm_out": self.usage.llm_out,
            "tts_chars": self.usage.tts_chars,
        }


class CoachSession:
    def __init__(
        self,
        services,
        profile: Profile,
        send_json: SendJson,
        send_bytes: SendBytes,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.s = services
        self.profile = profile
        self.send_json = send_json
        self.send_bytes = send_bytes
        self.clock = clock
        self.usage = Usage()
        self.turns: list[Turn] = []
        self.history: list[dict] = []
        self._audio_bytes = 0
        self._arrival_ends: list[float] = []  # audio seconds at end of each received chunk
        self._arrival_walls: list[float] = []
        self._pending: list[str] = []
        self._last_word_end: float | None = None
        self._queue: asyncio.Queue[Turn | None] = asyncio.Queue()
        self._tasks: list[asyncio.Task] = []
        self._warm_task: asyncio.Task | None = None
        self._turn_open = False  # learner has started speaking in the current turn

    # ---- lifecycle -------------------------------------------------------
    async def start(self) -> None:
        await self.s.stt.connect()
        self._tasks = [
            asyncio.create_task(self._stt_loop()),
            asyncio.create_task(self._turn_worker()),
        ]

    async def feed_audio(self, pcm: bytes) -> None:
        self._audio_bytes += len(pcm)
        self._arrival_ends.append(self._audio_bytes / 2 / STT_SAMPLE_RATE)
        self._arrival_walls.append(self.clock())
        await self.s.stt.send(pcm)

    async def close(self, timeout: float = 15.0) -> dict:
        """Flush STT, let the last turn finish, return the session summary."""
        stt_loop, worker = self._tasks
        await self.s.stt.finish()
        try:
            await asyncio.wait_for(stt_loop, timeout=5)
        except asyncio.TimeoutError:
            stt_loop.cancel()
        self._end_turn()  # anything said but not yet closed by the STT
        await self._queue.put(None)
        try:
            await asyncio.wait_for(worker, timeout=timeout)
        except asyncio.TimeoutError:
            worker.cancel()
        self.usage.stt_seconds = self._audio_bytes / 2 / STT_SAMPLE_RATE
        return {
            "profile": self.profile.name,
            "llm_model": self.profile.llm_model,
            "stt_seconds": round(self.usage.stt_seconds, 3),
            "llm_in": self.usage.llm_in,
            "llm_out": self.usage.llm_out,
            "tts_chars": self.usage.tts_chars,
            "turns": [t.metrics() for t in self.turns],
        }

    # ---- STT side ---------------------------------------------------------
    def wall_at(self, audio_s: float) -> float:
        """Server time at which the chunk holding audio second ``audio_s`` arrived."""
        i = bisect.bisect_left(self._arrival_ends, audio_s - 1e-9)
        i = min(i, len(self._arrival_walls) - 1)
        return self._arrival_walls[i]

    async def _stt_loop(self) -> None:
        async for ev in self.s.stt.events():
            if ev.text and not self._turn_open:
                self._turn_open = True
                self._warm()  # the learner started a new turn
            if ev.kind == "partial":
                if ev.text:
                    await self.send_json(
                        {"type": "transcript", "final": False, "text": " ".join(self._pending + [ev.text])}
                    )
            elif ev.kind == "final":
                if ev.text:
                    self._pending.append(ev.text)
                    self._last_word_end = ev.last_word_end
                    await self.send_json({"type": "transcript", "final": True, "text": " ".join(self._pending)})
                if ev.speech_final and self.profile.turn_detect == "endpointing":
                    self._end_turn()
            elif ev.kind == "utterance_end":
                self._end_turn()

    def _warm(self) -> None:
        if not self.profile.warm_connections:
            return

        async def go():
            await asyncio.gather(self.s.llm.warm(), self.s.tts.warm(), return_exceptions=True)

        self._warm_task = asyncio.create_task(go())

    def _end_turn(self) -> None:
        if not self._pending:
            return
        text = " ".join(self._pending)
        now = self.clock()
        end = self.wall_at(self._last_word_end) if self._last_word_end is not None else now
        self._pending, self._last_word_end = [], None
        self._turn_open = False
        self._queue.put_nowait(Turn(user_text=text, speech_end=min(end, now), detected=now))

    # ---- LLM + TTS side ---------------------------------------------------
    async def _turn_worker(self) -> None:
        while (turn := await self._queue.get()) is not None:
            try:
                await self._run_turn(turn)
            except Exception as e:  # keep the session alive; report the error
                await self.send_json({"type": "error", "message": f"{type(e).__name__}: {e}"})

    async def _run_turn(self, turn: Turn) -> None:
        await self.send_json({"type": "turn_start", "user_text": turn.user_text})
        keep = self.history[-2 * self.profile.max_history_turns :]
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, *keep, {"role": "user", "content": turn.user_text}]
        sentences: asyncio.Queue[str | None] = asyncio.Queue()
        tts_task = asyncio.create_task(self._speak(sentences, turn))
        chunker = SentenceChunker()
        try:
            async for delta in self.s.llm.stream(messages):
                if turn.llm_first_token is None:
                    turn.llm_first_token = self.clock()
                turn.coach_text += delta
                await self.send_json({"type": "coach_text", "delta": delta})
                if self.profile.stream_tts:
                    for s in chunker.feed(delta):
                        sentences.put_nowait(s)
            turn.llm_done = self.clock()
            rest = chunker.flush() if self.profile.stream_tts else [turn.coach_text.strip()]
            for s in rest:
                if s:
                    sentences.put_nowait(s)
        finally:
            sentences.put_nowait(None)
            await tts_task
        turn.usage.llm_in, turn.usage.llm_out = self.s.llm.last_usage
        self.usage.add(turn.usage)
        self.history += [
            {"role": "user", "content": turn.user_text},
            {"role": "assistant", "content": turn.coach_text},
        ]
        self.turns.append(turn)
        await self.send_json({"type": "turn_end", "metrics": turn.metrics()})

    async def _speak(self, sentences: asyncio.Queue, turn: Turn) -> None:
        while (s := await sentences.get()) is not None:
            if turn.first_tts_request is None:
                turn.first_tts_request = self.clock()
            turn.usage.tts_chars += len(s)
            async for pcm in self.s.tts.stream(s):
                if turn.first_audio is None:
                    turn.first_audio = self.clock()
                turn.audio_bytes += len(pcm)
                await self.send_bytes(pcm)
        turn.audio_done = self.clock()
