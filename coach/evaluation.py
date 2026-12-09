"""Rule-based scoring of coach replies against the eval set.

An item with a mistake passes when the reply contains "small fix" and every
expected phrase (each phrase may list alternatives separated by "|").
An item without a mistake passes when the reply does not contain "small fix".
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .text import normalize


@dataclass
class Item:
    id: str
    text: str
    has_error: bool
    expect: list[str]


def load_items(path: Path) -> list[Item]:
    return [Item(**json.loads(line)) for line in path.read_text().splitlines() if line.strip()]


def score(item: Item, reply: str) -> dict:
    r = normalize(reply)
    flagged = "small fix" in r
    if not item.has_error:
        return {"id": item.id, "pass": not flagged, "flagged": flagged, "missing": []}
    missing = [p for p in item.expect if not any(normalize(alt) in r for alt in p.split("|"))]
    return {"id": item.id, "pass": flagged and not missing, "flagged": flagged, "missing": missing}


def summarize(scores: list[dict], items: dict[str, Item]) -> dict:
    err = [s for s in scores if items[s["id"]].has_error]
    ok = [s for s in scores if not items[s["id"]].has_error]
    return {
        "n": len(scores),
        "correction_accuracy": sum(s["pass"] for s in err) / len(err) if err else None,
        "missed_or_wrong": [s["id"] for s in err if not s["pass"]],
        "false_correction_rate": sum(s["flagged"] for s in ok) / len(ok) if ok else None,
        "false_corrections": [s["id"] for s in ok if s["flagged"]],
        "overall_pass": sum(s["pass"] for s in scores) / len(scores),
    }
