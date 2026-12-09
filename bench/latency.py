"""End-to-end benchmark over the real WebSocket with real vendors.

For each eval sentence: open /ws?profile=..., stream its WAV in 20 ms frames at
real-time pace, then keep streaming silence (a quiet mic) until the coach's turn
ends. The client records when it sent the frame holding the last speech sample
and when the first coach audio frame arrived: that gap is the client-side
voice-to-voice latency (local network only; browser playback buffer not included).

    .venv/bin/python -m bench.latency --profiles baseline improved --repeats 2
"""
from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import time
import wave
from array import array

import httpx
import websockets

from coach.config import PRICES, PROFILES, ROOT, STT_SAMPLE_RATE
from coach.evaluation import load_items, score, summarize
from coach.metrics import Usage, cost_usd, percentile

FRAME = 640  # 20 ms of 16 kHz int16
PORT = 8765


def speech_end_seconds(pcm: bytes, threshold: int = 300) -> float:
    """End of the last 10 ms window whose peak is above ``threshold``."""
    a = array("h", pcm)
    win = STT_SAMPLE_RATE // 100
    last = 0
    for i in range(0, len(a), win):
        if max(abs(x) for x in a[i : i + win]) > threshold:
            last = min(i + win, len(a))
    return last / STT_SAMPLE_RATE


async def run_item(profile: str, pcm: bytes, timeout: float = 25.0) -> dict:
    end_s = speech_end_seconds(pcm)
    end_frame = int(end_s * STT_SAMPLE_RATE * 2) // FRAME  # index of frame holding the last speech sample
    frames = [pcm[i : i + FRAME].ljust(FRAME, b"\0") for i in range(0, len(pcm), FRAME)]
    async with websockets.connect(f"ws://127.0.0.1:{PORT}/ws?profile={profile}", max_size=None) as ws:
        assert json.loads(await ws.recv())["type"] == "ready"
        state = {"t_end": None, "first_audio": None, "turn_ends": [], "turn_starts": 0, "done": False}

        async def sender():
            t0 = time.perf_counter()
            k = 0
            while not state["done"] and time.perf_counter() - t0 < timeout:
                await asyncio.sleep(max(0.0, t0 + k * 0.02 - time.perf_counter()))
                await ws.send(frames[k] if k < len(frames) else b"\0" * FRAME)
                if k == end_frame:
                    state["t_end"] = time.perf_counter()
                k += 1
            await ws.send(json.dumps({"type": "stop"}))

        async def receiver():
            async for msg in ws:
                if isinstance(msg, bytes):
                    if state["first_audio"] is None and state["t_end"] is not None:
                        state["first_audio"] = time.perf_counter()
                    continue
                m = json.loads(msg)
                if m["type"] == "turn_start":
                    state["turn_starts"] += 1
                elif m["type"] == "turn_end":
                    state["turn_ends"].append(m["metrics"])
                    state["done"] = True
                elif m["type"] == "session_end":
                    return m["summary"]
                elif m["type"] == "error":
                    print("server error:", m["message"], file=sys.stderr)

        send_task = asyncio.create_task(sender())
        summary = await receiver()
        await send_task
    turn = state["turn_ends"][0] if state["turn_ends"] else {}
    client_ms = (
        round((state["first_audio"] - state["t_end"]) * 1000, 1)
        if state["first_audio"] and state["t_end"]
        else None
    )
    return {"client_v2v_ms": client_ms, "speech_s": round(end_s, 3), "turn": turn,
            "turns": len(summary["turns"]) if summary else 0, "summary": summary}


def stats(xs: list[float]) -> dict:
    xs = [x for x in xs if x is not None]
    return {"n": len(xs), "p50": round(percentile(xs, 50)), "p95": round(percentile(xs, 95)),
            "mean": round(sum(xs) / len(xs))} if xs else {"n": 0}


def aggregate(profile: str, rows: list[dict], items) -> dict:
    prof = PROFILES[profile]
    ok = [r for r in rows if r["turn"]]
    by_id = {i.id: i for i in items}
    scores = [score(by_id[r["id"]], r["turn"].get("coach_text", "")) for r in ok]
    # Conversation-time model per turn: learner speech + wait + coach speech.
    convo_s = sum(r["speech_s"] + (r["client_v2v_ms"] or 0) / 1000 + r["turn"]["coach_audio_s"] for r in ok)
    u = Usage(stt_seconds=convo_s,  # the mic streams for the whole conversation
              llm_in=sum(r["turn"]["llm_in"] for r in ok), llm_out=sum(r["turn"]["llm_out"] for r in ok),
              tts_chars=sum(r["turn"]["tts_chars"] for r in ok))
    c = cost_usd(u, prof.llm_model)
    return {
        "profile": profile,
        "settings": {k: getattr(prof, k) for k in ("turn_detect", "stream_tts", "reasoning_effort", "llm_model",
                                                   "endpointing_ms", "utterance_end_ms")},
        "runs": len(rows), "completed": len(ok),
        "split_turns": sum(1 for r in rows if r["turns"] > 1),
        "client_voice_to_voice_ms": stats([r["client_v2v_ms"] for r in ok]),
        "server_voice_to_voice_ms": stats([r["turn"]["voice_to_voice_ms"] for r in ok]),
        "stt_wait_ms": stats([r["turn"]["stt_wait_ms"] for r in ok]),
        "llm_ttft_ms": stats([r["turn"]["llm_ttft_ms"] for r in ok]),
        "tts_ttfb_ms": stats([r["turn"]["tts_ttfb_ms"] for r in ok]),
        "conversation_minutes": round(convo_s / 60, 2),
        "cost_per_min_usd": {k: round(v / (convo_s / 60), 5) for k, v in c.items()},
        "audio_path_eval": summarize(scores, by_id),
        "transcripts_differing": sum(
            1 for r in ok if r["turn"]["user_text"].strip().lower().rstrip(".?!") != by_id[r["id"]].text.lower().rstrip(".?!")
        ),
    }


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profiles", nargs="+", default=["baseline", "improved"])
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--only", nargs="*", help="eval item ids")
    args = ap.parse_args()
    items = load_items(ROOT / "bench/data/eval_set.jsonl")
    if args.only:
        items = [i for i in items if i.id in args.only]
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "coach.server:app", "--port", str(PORT),
                               "--log-level", "warning"], cwd=ROOT)
    try:
        for _ in range(50):
            try:
                httpx.get(f"http://127.0.0.1:{PORT}/", timeout=1)
                break
            except httpx.HTTPError:
                await asyncio.sleep(0.2)
        report = {"date": time.strftime("%Y-%m-%d %H:%M"), "prices": PRICES, "profiles": {}}
        for profile in args.profiles:
            rows = []
            for rep in range(args.repeats):
                for it in items:
                    with wave.open(str(ROOT / f"bench/data/audio/{it.id}.wav")) as w:
                        pcm = w.readframes(w.getnframes())
                    r = await run_item(profile, pcm)
                    r.update(id=it.id, repeat=rep)
                    rows.append(r)
                    print(f"{profile:14s} {it.id} client={r['client_v2v_ms']} ms  turns={r['turns']}  "
                          f"{r['turn'].get('coach_text', '')[:60]!r}", flush=True)
            agg = aggregate(profile, rows, items)
            report["profiles"][profile] = agg
            (ROOT / f"results/latency_{profile}.json").write_text(json.dumps({"aggregate": agg, "rows": rows}, indent=2))
            print(json.dumps(agg, indent=2), flush=True)
        name = "results/latency_summary.json" if not args.only else "results/latency_smoke.json"
        (ROOT / name).write_text(json.dumps(report, indent=2))
    finally:
        server.terminate()
        server.wait()


if __name__ == "__main__":
    asyncio.run(main())
