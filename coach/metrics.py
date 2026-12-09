"""Latency percentiles and per-minute cost."""
from __future__ import annotations

import math
from dataclasses import dataclass

from .config import PRICES


def percentile(values: list[float], p: float) -> float:
    """Linear-interpolated percentile (same as numpy's default)."""
    if not values:
        raise ValueError("no values")
    xs = sorted(values)
    k = (len(xs) - 1) * p / 100
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


@dataclass
class Usage:
    stt_seconds: float = 0.0  # audio streamed to STT (billed by streamed duration)
    llm_in: int = 0
    llm_out: int = 0
    tts_chars: int = 0

    def add(self, other: "Usage") -> None:
        self.stt_seconds += other.stt_seconds
        self.llm_in += other.llm_in
        self.llm_out += other.llm_out
        self.tts_chars += other.tts_chars


def cost_usd(u: Usage, llm_model: str) -> dict[str, float]:
    pin, pout = PRICES["llm_per_1m"][llm_model]
    parts = {
        "stt": u.stt_seconds / 60 * PRICES["stt_per_min"],
        "llm": u.llm_in / 1e6 * pin + u.llm_out / 1e6 * pout,
        "tts": u.tts_chars / 1000 * PRICES["tts_per_1k_chars"],
    }
    parts["total"] = sum(parts.values())
    return parts


def cost_per_minute(u: Usage, llm_model: str, conversation_seconds: float) -> dict[str, float]:
    minutes = conversation_seconds / 60
    return {k: v / minutes for k, v in cost_usd(u, llm_model).items()}
