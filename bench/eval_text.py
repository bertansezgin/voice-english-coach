"""Correction quality on typed text (no audio): eval set -> LLM -> rule-based score.

    .venv/bin/python -m bench.eval_text --profile improved --repeats 3
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from coach.config import PROFILES, ROOT, load_keys
from coach.evaluation import load_items, score, summarize
from coach.prompts import SYSTEM_PROMPT
from coach.services import GroqLLM


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="improved")
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    prof = PROFILES[args.profile]
    llm = GroqLLM(load_keys().groq, prof)
    items = load_items(ROOT / "bench/data/eval_set.jsonl")
    rows = []
    for r in range(args.repeats):
        for it in items:
            msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": it.text}]
            reply = "".join([d async for d in llm.stream(msgs)])
            s = score(it, reply)
            rows.append({**s, "repeat": r, "reply": reply})
            print(f"{it.id} {'PASS' if s['pass'] else 'FAIL'}  {reply[:90]!r}")
    summary = summarize(rows, {i.id: i for i in items})
    out = ROOT / f"results/eval_text_{prof.name}.json"
    out.write_text(json.dumps({"profile": prof.name, "model": prof.llm_model,
                               "reasoning_effort": prof.reasoning_effort, "repeats": args.repeats,
                               "date": time.strftime("%Y-%m-%d"), "summary": summary, "rows": rows}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
