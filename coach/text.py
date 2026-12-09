"""Text helpers: split streamed LLM output into speakable sentences."""
from __future__ import annotations

import re

_BOUNDARY = re.compile(r"[.!?][\"'”’)\]]*\s+")


class SentenceChunker:
    """Feed LLM deltas; get back complete sentences as soon as they end.

    A sentence is emitted only if it has at least ``min_chars`` characters, so a
    very short opener like "Nice!" is merged with the next sentence instead of
    becoming its own TTS request.
    """

    def __init__(self, min_chars: int = 12) -> None:
        self.min_chars = min_chars
        self._buf = ""

    def feed(self, delta: str) -> list[str]:
        self._buf += delta
        out: list[str] = []
        start = 0
        for m in _BOUNDARY.finditer(self._buf):
            candidate = self._buf[start : m.end()].strip()
            if len(candidate) >= self.min_chars:
                out.append(candidate)
                start = m.end()
        self._buf = self._buf[start:]
        return out

    def flush(self) -> list[str]:
        rest, self._buf = self._buf.strip(), ""
        return [rest] if rest else []


def normalize(text: str) -> str:
    """Lowercase, unify quotes, drop punctuation (keep apostrophes), squash spaces."""
    text = text.lower().replace("’", "'").replace("‘", "'")
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()
