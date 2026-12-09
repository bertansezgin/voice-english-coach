"""Print the README tables from results/*.json.

    .venv/bin/python -m bench.report
"""
from __future__ import annotations

import json

from coach.config import ROOT

ORDER = ["baseline", "stream_tts", "low_reasoning", "endpointing", "improved"]
CHANGE = {
    "baseline": "first version: wait for UtteranceEnd (1 s), speak the full reply at once, reasoning medium",
    "stream_tts": "+ speak sentence by sentence while the LLM writes",
    "low_reasoning": "+ reasoning effort low",
    "endpointing": "+ end the turn on Deepgram endpointing (300 ms silence)",
    "improved": "+ open LLM/TTS connections when the learner starts speaking",
}


def main() -> None:
    s = json.loads((ROOT / "results/latency_summary.json").read_text())
    print(f"Run: {s['date']}\n")
    print("| Profile | Change | Voice-to-voice p50 | p95 | STT wait p50 | LLM first token p50 | TTS first byte p50 | Audio-path pass | Cost / min |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name in ORDER:
        a = s["profiles"].get(name)
        if not a:
            continue
        v = a["client_voice_to_voice_ms"]
        ev = a["audio_path_eval"]
        print(f"| {name} | {CHANGE[name]} | {v['p50']} ms | {v['p95']} ms | {a['stt_wait_ms']['p50']} ms | "
              f"{a['llm_ttft_ms']['p50']} ms | {a['tts_ttfb_ms']['p50']} ms | "
              f"{round(ev['overall_pass'] * ev['n'])}/{ev['n']} | ${a['cost_per_min_usd']['total']:.4f} |")
    print()
    for name in ORDER:
        a = s["profiles"].get(name)
        if a:
            c = a["cost_per_min_usd"]
            print(f"- {name}: runs {a['completed']}/{a['runs']}, split turns {a['split_turns']}, "
                  f"transcripts differing from the script {a['transcripts_differing']}, "
                  f"cost/min stt ${c['stt']:.4f} llm ${c['llm']:.5f} tts ${c['tts']:.4f}, "
                  f"misses {a['audio_path_eval']['missed_or_wrong']}, false fixes {a['audio_path_eval']['false_corrections']}")
    print()
    for name in ("baseline", "improved"):
        p = ROOT / f"results/eval_text_{name}.json"
        if p.exists():
            e = json.loads(p.read_text())
            m = e["summary"]
            print(f"- text eval {name} ({e['model']}, reasoning {e['reasoning_effort']}, {e['repeats']}x26): "
                  f"correction accuracy {m['correction_accuracy']:.3f}, false correction rate {m['false_correction_rate']:.3f}, "
                  f"misses {m['missed_or_wrong']}, false fixes {m['false_corrections']}")


if __name__ == "__main__":
    main()
