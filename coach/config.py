"""Settings, run profiles and unit prices."""
from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# Pay-as-you-go list prices in USD, read from the vendors' pages on 2026-12-10.
#   deepgram.com/pricing: Nova-3 monolingual streaming $0.0048/min (promo, was $0.0077),
#                         Aura-2 TTS $0.030 per 1k characters.
#   console.groq.com/docs/models: price per 1M tokens (input, output).
PRICES = {
    "stt_per_min": 0.0048,
    "tts_per_1k_chars": 0.030,
    "llm_per_1m": {
        "openai/gpt-oss-20b": (0.17, 0.36),
        "openai/gpt-oss-120b": (0.33, 0.71),
    },
}

STT_SAMPLE_RATE = 16_000  # mic audio the browser sends: 16 kHz mono int16
TTS_SAMPLE_RATE = 24_000  # coach audio the server sends: 24 kHz mono int16


@dataclass(frozen=True)
class Profile:
    """One pipeline configuration. Benchmarks compare profiles."""

    name: str
    turn_detect: str = "endpointing"  # "endpointing" (speech_final) or "utterance_end"
    stream_tts: bool = True  # speak sentence by sentence while the LLM is still writing
    reasoning_effort: str = "low"
    llm_model: str = "openai/gpt-oss-20b"
    endpointing_ms: int = 300
    utterance_end_ms: int = 1000
    stt_model: str = "nova-3"
    tts_voice: str = "aura-2-thalia-en"
    max_history_turns: int = 6
    warm_connections: bool = False  # open TLS connections early, on the learner's first partial transcript


# baseline = the first working version; the others add one change at a time.
PROFILES: dict[str, Profile] = {}
PROFILES["baseline"] = Profile(
    name="baseline", turn_detect="utterance_end", stream_tts=False, reasoning_effort="medium"
)
PROFILES["stream_tts"] = replace(PROFILES["baseline"], name="stream_tts", stream_tts=True)
PROFILES["low_reasoning"] = replace(PROFILES["stream_tts"], name="low_reasoning", reasoning_effort="low")
PROFILES["endpointing"] = replace(PROFILES["low_reasoning"], name="endpointing", turn_detect="endpointing")
PROFILES["improved"] = replace(PROFILES["endpointing"], name="improved", warm_connections=True)


@dataclass(frozen=True)
class Keys:
    deepgram: str
    groq: str


def load_keys() -> Keys:
    dg, gq = os.getenv("DEEPGRAM_API_KEY", ""), os.getenv("GROQ_API_KEY", "")
    if not dg or not gq:
        raise RuntimeError("Set DEEPGRAM_API_KEY and GROQ_API_KEY in .env (see .env.example)")
    return Keys(deepgram=dg, groq=gq)
