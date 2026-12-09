"""Synthesize the eval sentences as learner audio (16 kHz mono WAV) with Deepgram Aura-2.

The benchmark streams these files at real-time pace, like a microphone would.
    .venv/bin/python -m bench.make_audio
"""
from __future__ import annotations

import asyncio
import wave

import httpx

from coach.config import ROOT, STT_SAMPLE_RATE, load_keys
from coach.evaluation import load_items

VOICE = "aura-2-apollo-en"
OUT = ROOT / "bench/data/audio"


async def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    key = load_keys().deepgram
    params = {"model": VOICE, "encoding": "linear16", "sample_rate": STT_SAMPLE_RATE, "container": "none"}
    async with httpx.AsyncClient(timeout=30, headers={"Authorization": f"Token {key}"}) as c:
        for it in load_items(ROOT / "bench/data/eval_set.jsonl"):
            r = await c.post("https://api.deepgram.com/v1/speak", params=params, json={"text": it.text})
            r.raise_for_status()
            with wave.open(str(OUT / f"{it.id}.wav"), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(STT_SAMPLE_RATE)
                w.writeframes(r.content)
            print(it.id, round(len(r.content) / 2 / STT_SAMPLE_RATE, 2), "s")


if __name__ == "__main__":
    asyncio.run(main())
